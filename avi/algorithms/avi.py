import time
from typing import NamedTuple

import equinox as eqx
import flashbax as fbx
import jax
import jax.numpy as jnp


@eqx.filter_jit
def compute_greedy_negamax(state, net, net_state, env):
    """One-step greedy lookahead used by the C4 AVI experiment."""
    n_actions = state.legal_action_mask.shape[-1]
    next_states = jax.vmap(env.step, in_axes=(None, 0))(state, jnp.arange(n_actions))

    (_, values), _ = jax.vmap(net, in_axes=(0, None), out_axes=(0, None))(next_states, net_state)
    rewards = next_states.rewards[..., state.current_player]
    rewards -= (1 - next_states.terminated) * values * env.gamma

    action = jnp.argmax(jnp.where(state.legal_action_mask, rewards, -jnp.inf))
    terminal_value = state.rewards[state.current_player]
    value = jnp.where(state.terminated, terminal_value, rewards[action])
    return action, value


def loss_fn(net, net_state, obs, values, masks):
    values = values.astype(jnp.float32)
    fwd_batch = jax.vmap(net.forward, in_axes=(0, None), out_axes=(0, None), axis_name="batch")
    (_, predictions), net_state = fwd_batch(obs, net_state)
    value_loss = jnp.sum((predictions - values) ** 2 * masks) / jnp.sum(masks)
    return value_loss, ({"value_loss": value_loss, "policy_loss": 0.0}, net_state)


def collect_step(state, random_key, epsilon, net, net_state, init_state, env):
    greedy_action, value = compute_greedy_negamax(state, net, net_state, env)

    random_key, choice_key = jax.random.split(random_key)
    random_action = jax.random.choice(
        choice_key,
        jnp.arange(env.n_actions, dtype=jnp.uint8),
        p=state.legal_action_mask / state.legal_action_mask.sum(),
    )

    random_key, epsilon_key = jax.random.split(random_key)
    use_random_action = jax.random.bernoulli(epsilon_key, epsilon)
    action = jnp.where(use_random_action, random_action, greedy_action)
    next_state = env.step(state, action)

    step_reward = next_state.rewards[state.current_player]
    step_terminated = next_state.terminated
    completed_length = jnp.where(step_terminated, state.step_count + 1, 0)
    next_state = jax.tree.map(lambda x, y: jnp.where(step_terminated, x, y), init_state, next_state)

    return next_state, (
        state.observation,
        state.legal_action_mask,
        value,
        ~state.terminated,
        step_reward,
        step_terminated,
        completed_length,
    )


@eqx.filter_jit
def vmap_collect_n_steps(states, random_keys, net, net_state, init_state, epsilon, env, n):
    def collect_one(state, random_key):
        def body_fn(carry, _):
            state, random_key = carry
            random_key, subkey = jax.random.split(random_key)
            next_state, data = collect_step(state, subkey, epsilon, net, net_state, init_state, env)
            return (next_state, random_key), data

        (state, _), data = jax.lax.scan(body_fn, (state, random_key), None, length=n)
        return state, data

    next_states, data = jax.vmap(collect_one)(states, random_keys)
    observations, legal_actions, values, masks, rewards, terminated, lengths = data
    return (
        next_states,
        ViData(
            obs=observations.reshape(-1, *observations.shape[2:]),
            lam=legal_actions.reshape(-1, *legal_actions.shape[2:]),
            value=values.reshape(-1, *values.shape[2:]),
            mask=masks.reshape(-1, *masks.shape[2:]),
        ),
        terminated.sum(),
        lengths.sum(),
    )


def train(net, net_state, optimizer, opt_state, obs, values, masks):
    (_, (metrics, net_state)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        net, net_state, obs, values, masks
    )
    updates, opt_state = optimizer.update(grads, opt_state)
    net = eqx.apply_updates(net, updates)
    return net, net_state, opt_state, metrics


@eqx.filter_jit
def do_n_steps_from_buffer(
    net, net_state, buffer_state, opt_state, random_key, buffer, optimizer, n_steps, env, sample_sym
):
    params, static = eqx.partition(net, eqx.is_inexact_array)

    def body_fn(carry, _):
        params, net_state, opt_state, random_key = carry
        net = eqx.combine(params, static)
        random_key, subkey = jax.random.split(random_key)
        data = buffer.sample(buffer_state, subkey).experience
        if sample_sym:
            batch_size = data.obs.shape[0]
            random_key, *symmetry_keys = jax.random.split(random_key, batch_size + 1)
            observations, legal_actions, _ = jax.vmap(env.sample_sym)(
                data.obs,
                data.lam,
                jnp.zeros((batch_size, env.n_actions), dtype=jnp.float32),
                jnp.asarray(symmetry_keys),
            )
            data = data._replace(obs=observations, lam=legal_actions)
        net, net_state, opt_state, metrics = train(
            net, net_state, optimizer, opt_state, data.obs, data.value, data.mask
        )
        params = eqx.filter(net, eqx.is_inexact_array)
        return (params, net_state, opt_state, random_key), metrics

    (params, net_state, opt_state, _), metrics = jax.lax.scan(
        body_fn, (params, net_state, opt_state, random_key), None, length=n_steps
    )
    return eqx.combine(params, static), net_state, opt_state, metrics


class ViData(NamedTuple):
    obs: jax.Array
    lam: jax.Array
    value: jax.Array
    mask: jax.Array


class ViTrainer:
    def __init__(
        self,
        n_envs,
        n_collect_steps,
        batch_size,
        buffer_size,
        n_train_steps,
        greedy_epsilon,
        sample_sym,
        env,
        opt,
    ):
        self.n_envs = n_envs
        self.n_collect_steps = n_collect_steps
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.n_train_steps = n_train_steps
        self.greedy_epsilon = greedy_epsilon
        self.sample_sym = sample_sym
        self.env = env
        self.opt = opt
        self.init_state = jax.jit(env.init)()
        self.buffer = fbx.make_item_buffer(
            max_length=buffer_size,
            min_length=batch_size,
            sample_batch_size=batch_size,
            add_batches=True,
        )
        self.add_fn = jax.jit(self.buffer.add)
        self.n_terminated = 0
        self.n_completed = 0

    def init_buffer(self):
        return self.buffer.init(
            ViData(
                obs=self.init_state.observation,
                lam=self.init_state.legal_action_mask,
                value=jnp.zeros((), dtype=jnp.float32),
                mask=jnp.ones((), dtype=bool),
            )
        )

    def iter(self, random_key, states, net, net_state, opt_state, buffer_state):
        random_key, *subkeys = jax.random.split(random_key, self.n_envs + 1)
        t0 = time.time()
        states, data, n_terminated, n_completed = vmap_collect_n_steps(
            states,
            jnp.asarray(subkeys),
            eqx.nn.inference_mode(net),
            net_state,
            self.init_state,
            self.greedy_epsilon,
            self.env,
            self.n_collect_steps,
        )
        self.n_terminated += n_terminated
        self.n_completed += n_completed
        data = jax.block_until_ready(data)
        collect_duration = time.time() - t0

        random_key, subkey = jax.random.split(random_key)
        t0 = time.time()
        buffer_state = self.add_fn(buffer_state, data)
        net, net_state, opt_state, metrics = do_n_steps_from_buffer(
            net,
            net_state,
            buffer_state,
            opt_state,
            subkey,
            self.buffer,
            self.opt,
            self.n_train_steps,
            self.env,
            self.sample_sym,
        )
        net, opt_state, metrics = jax.block_until_ready((net, opt_state, metrics))

        metrics["collect_duration"] = collect_duration
        metrics["train_duration"] = time.time() - t0
        metrics["avg_episode_length"] = jnp.where(
            self.n_terminated > 0, self.n_completed / self.n_terminated, 0.0
        ).item()
        return states, net, net_state, opt_state, buffer_state, metrics
