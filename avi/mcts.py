import functools as ft

import equinox as eqx
import jax
import jax.numpy as jnp
import mctx


@eqx.filter_jit
def mcts_action(random_key, state, n_simulations, env):
    def logits_fn(state):
        """
        Returns uniform logits over all legal actions.
        """
        next_states = jax.vmap(env.step, in_axes=(None, 0))(state, jnp.arange(env.n_actions))

        rewards = next_states.rewards[:, state.current_player]
        winning_moves = (rewards == 1).astype(jnp.float32)
        non_losing_moves = (rewards != -1).astype(jnp.float32)
        lam = state.legal_action_mask.astype(jnp.float32)
        return lam * 100 + non_losing_moves * 200 + winning_moves * 300

    def value_fn(state, random_key):
        return rollout(state, random_key).astype(jnp.float32)

    def rollout(state, random_key):
        def cond(a):
            state, *_ = a
            return ~state.terminated

        def step(a):
            state, key = a
            key, subkey = jax.random.split(key)

            action = jax.random.categorical(subkey, logits_fn(state))
            state = env.step(state, action)
            return state, key

        leaf, _ = jax.lax.while_loop(cond, step, (state, random_key))

        return leaf.rewards[state.current_player]

    def root_fn(state, random_key):
        return mctx.RootFnOutput(
            prior_logits=logits_fn(state),
            value=value_fn(state, random_key),
            embedding=state,
        )

    def _recurrent_fn(params, random_key, action, embedding):
        state = embedding

        # Play the action.
        state = env.step(state, action)
        value = value_fn(state, random_key)

        # Create the new MCTS node.
        recurrent_fn_output = mctx.RecurrentFnOutput(
            reward=state.rewards[embedding.current_player].astype(jnp.float32),
            discount=-1 * (1 - state.terminated).astype(jnp.float32),
            prior_logits=logits_fn(state),
            value=jnp.where(state.terminated, 0.0, value),
        )

        return recurrent_fn_output, state

    batch_size = 1
    key1, key2 = jax.random.split(random_key)
    policy_output = mctx.muzero_policy(
        params=None,
        rng_key=key1,
        root=jax.vmap(root_fn, (None, 0))(state, jax.random.split(key2, batch_size)),
        recurrent_fn=jax.vmap(_recurrent_fn, (None, None, 0, 0)),
        num_simulations=n_simulations,
        max_depth=env.max_depth,
        qtransform=ft.partial(mctx.qtransform_by_min_max, min_value=-1, max_value=1),
        dirichlet_fraction=0.0,
    )
    return policy_output.action[0]
