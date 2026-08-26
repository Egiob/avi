import time
from typing import NamedTuple

import equinox as eqx
import flashbax as fbx
import jax
import jax.numpy as jnp
import numpy as np

from avi.algorithms.az_core import az_policy
from avi.utils import normalize_probs, where


class SelfplayOutput(NamedTuple):
    obs: jax.Array
    lam: jax.Array
    reward: jax.Array
    terminated: jax.Array
    action_weights: jax.Array


class Sample(NamedTuple):
    obs: jax.Array
    lam: jax.Array
    policy_tgt: jax.Array
    value_tgt: jax.Array
    mask: jax.Array


class UnfinishedBuffer:
    """Stores episode tails until a complete episode is available."""

    def __init__(self, n_envs: int):
        self.n_envs = n_envs
        self.buffers = [[] for _ in range(n_envs)]

    def add_and_flush(self, chunk):
        chunk = jax.device_get(chunk)
        n_steps = chunk.terminated.shape[0]
        completed_episodes = []

        for env_idx in range(self.n_envs):
            term_indices = np.where(chunk.terminated[:, env_idx])[0]
            start_idx = 0

            for term_idx in term_indices:
                end_idx = term_idx + 1
                chunk_slice = jax.tree.map(lambda x: x[start_idx:end_idx, env_idx], chunk)
                self.buffers[env_idx].append(chunk_slice)
                completed_episodes.append(
                    jax.tree.map(lambda *arrays: np.concatenate(arrays, axis=0), *self.buffers[env_idx])
                )
                self.buffers[env_idx] = []
                start_idx = end_idx

            if start_idx < n_steps:
                self.buffers[env_idx].append(jax.tree.map(lambda x: x[start_idx:n_steps, env_idx], chunk))

        return completed_episodes


@eqx.filter_jit
def vmap_collect_n_steps(
    net,
    net_state,
    states,
    init_states,
    random_key,
    n_simulations,
    n_steps,
    env,
    pb_c_base,
    pb_c_init,
    dirichlet_fraction,
    dirichlet_alpha,
    temperature,
) -> SelfplayOutput:
    batch_size = jax.tree.leaves(states)[0].shape[0]
    use_kernels = jax.default_backend() != "cpu"

    def step_fn(states, key):
        observation = states.observation
        current_player = states.current_player
        action, action_weights, _ = az_policy(
            net,
            net_state,
            states,
            key,
            n_simulations=n_simulations,
            env=env,
            use_simulate_kernel=use_kernels,
            use_backward_kernel=use_kernels,
            pb_c_base=pb_c_base,
            pb_c_init=pb_c_init,
            dirichlet_fraction=dirichlet_fraction,
            dirichlet_alpha=dirichlet_alpha,
            temperature=temperature,
        )
        new_states = jax.vmap(env.step)(states, action)
        output = SelfplayOutput(
            obs=observation,
            lam=states.legal_action_mask,
            action_weights=action_weights,
            reward=new_states.rewards[jnp.arange(batch_size), current_player],
            terminated=new_states.terminated,
        )
        new_states = jax.vmap(where)(new_states.terminated, init_states, new_states)
        return new_states, output

    keys = jax.random.split(random_key, n_steps)
    return jax.lax.scan(step_fn, states, keys)


def compute_loss_input_numpy(data: SelfplayOutput) -> Sample:
    episode_length = data.reward.shape[0]
    signs = ((-1) ** np.arange(episode_length, dtype=np.int32))[::-1]
    value_targets = signs * data.reward[-1]
    return Sample(
        obs=data.obs,
        lam=data.lam,
        policy_tgt=data.action_weights,
        value_tgt=value_targets.astype(np.float32),
        mask=np.ones_like(value_targets, dtype=bool),
    )


def loss_fn(net, net_state, samples: Sample):
    fwd_batch = jax.vmap(net.forward, in_axes=(0, None), out_axes=(0, None), axis_name="batch")
    (logits, values), net_state = fwd_batch(samples.obs, net_state)
    log_probs = jax.nn.log_softmax(logits, axis=-1)

    policy_targets = normalize_probs(samples.policy_tgt, axis=-1)
    policy_loss = -jnp.mean(policy_targets * log_probs)
    entropy = -jnp.mean(samples.policy_tgt * jnp.log(policy_targets + 1e-9))
    policy_loss -= entropy
    value_loss = jnp.sum((values - samples.value_tgt) ** 2 * samples.mask) / jnp.sum(samples.mask)
    return policy_loss + value_loss, (policy_loss, value_loss, net_state)


@eqx.filter_jit
def train(net, net_state, optimizer, opt_state, samples):
    grads, (policy_loss, value_loss, net_state) = eqx.filter_grad(loss_fn, has_aux=True)(net, net_state, samples)
    updates, opt_state = optimizer.update(grads, opt_state)
    net = eqx.apply_updates(net, updates)
    return net, net_state, opt_state, policy_loss, value_loss


@eqx.filter_jit
def do_n_steps_from_buffer(
    net, net_state, buffer_state, opt_state, random_key, buffer, optimizer, n_steps, env, sample_sym
):
    params, static = eqx.partition(net, eqx.is_inexact_array)

    def body_fn(carry, _):
        params, net_state, opt_state, random_key = carry
        net = eqx.combine(params, static)
        random_key, subkey = jax.random.split(random_key)
        samples = buffer.sample(buffer_state, subkey).experience
        if sample_sym:
            batch_size = samples.obs.shape[0]
            random_key, *symmetry_keys = jax.random.split(random_key, batch_size + 1)
            observations, legal_actions, policy_targets = jax.vmap(env.sample_sym)(
                samples.obs,
                samples.lam,
                samples.policy_tgt,
                jnp.asarray(symmetry_keys),
            )
            samples = samples._replace(obs=observations, lam=legal_actions, policy_tgt=policy_targets)
        net, net_state, opt_state, policy_loss, value_loss = train(net, net_state, optimizer, opt_state, samples)
        params = eqx.filter(net, eqx.is_inexact_array)
        return (params, net_state, opt_state, random_key), (policy_loss, value_loss)

    (params, net_state, opt_state, _), (policy_losses, value_losses) = jax.lax.scan(
        body_fn, (params, net_state, opt_state, random_key), None, length=n_steps
    )
    return (
        eqx.combine(params, static),
        net_state,
        opt_state,
        policy_losses,
        value_losses,
    )


class AzTrainer:
    def __init__(
        self,
        n_envs,
        n_collect_steps,
        n_simulations,
        n_train_steps,
        batch_size,
        buffer_size,
        opt,
        env,
        pb_c_base,
        pb_c_init,
        dirichlet_fraction,
        dirichlet_alpha,
        temperature,
        sample_sym,
    ):
        self.n_envs = n_envs
        self.n_collect_steps = n_collect_steps
        self.n_simulations = n_simulations
        self.n_train_steps = n_train_steps
        self.batch_size = batch_size
        self.pb_c_base = pb_c_base
        self.pb_c_init = pb_c_init
        self.dirichlet_fraction = dirichlet_fraction
        self.dirichlet_alpha = dirichlet_alpha
        self.temperature = temperature
        self.sample_sym = sample_sym
        self.env = env
        self.optimizer = opt
        self.init_state = jax.jit(env.init)()
        self.init_states = jax.tree.map(lambda x: jnp.repeat(x[None, ...], n_envs, axis=0), self.init_state)
        self.buffer = fbx.make_item_buffer(
            max_length=buffer_size,
            min_length=batch_size,
            sample_batch_size=batch_size,
            add_batches=True,
        )
        self.add_fn = jax.jit(self.buffer.add)
        self.stitcher = UnfinishedBuffer(n_envs)

    def init_buffer(self):
        return self.buffer.init(
            Sample(
                obs=self.init_state.observation,
                lam=self.init_state.legal_action_mask,
                policy_tgt=jnp.zeros(self.env.n_actions, dtype=jnp.float32),
                value_tgt=jnp.zeros((), dtype=jnp.float32),
                mask=jnp.zeros((), dtype=bool),
            )
        )

    def iter(self, random_key, states, net, net_state, opt_state, buffer_state):
        random_key, collect_key = jax.random.split(random_key)
        t0 = time.time()
        states, data = vmap_collect_n_steps(
            eqx.nn.inference_mode(net),
            net_state,
            states,
            self.init_states,
            collect_key,
            self.n_simulations,
            self.n_collect_steps,
            self.env,
            self.pb_c_base,
            self.pb_c_init,
            self.dirichlet_fraction,
            self.dirichlet_alpha,
            self.temperature,
        )
        states, data = jax.block_until_ready((states, data))
        collect_duration = time.time() - t0

        completed_episodes = self.stitcher.add_and_flush(data)
        all_samples = [compute_loss_input_numpy(episode) for episode in completed_episodes]
        if not all_samples:
            return (
                states,
                net,
                net_state,
                opt_state,
                buffer_state,
                {
                    "policy_loss": jnp.array(0.0),
                    "value_loss": jnp.array(0.0),
                    "avg_episode_length": jnp.array(0.0),
                    "collect_duration": collect_duration,
                    "train_duration": jnp.array(0.0),
                },
            )

        all_samples = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *all_samples)
        for start in range(0, all_samples.mask.shape[0], self.batch_size):
            batch = jax.tree.map(lambda x: x[start : start + self.batch_size], all_samples)
            buffer_state = self.add_fn(buffer_state, batch)
        buffer_state = jax.block_until_ready(buffer_state)

        random_key, train_key = jax.random.split(random_key)
        t0 = time.time()
        net, net_state, opt_state, policy_loss, value_loss = do_n_steps_from_buffer(
            net,
            net_state,
            buffer_state,
            opt_state,
            train_key,
            self.buffer,
            self.optimizer,
            self.n_train_steps,
            self.env,
            self.sample_sym,
        )
        net, opt_state, policy_loss, value_loss = jax.block_until_ready((net, opt_state, policy_loss, value_loss))

        metrics = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "avg_episode_length": jnp.array(0.0),
            "collect_duration": collect_duration,
            "train_duration": time.time() - t0,
        }
        return states, net, net_state, opt_state, buffer_state, metrics
