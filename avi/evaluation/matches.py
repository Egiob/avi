import equinox as eqx
import jax
import jax.numpy as jnp

from avi.policies import get_mcts_policy, get_random_policy


def play_against_policy(env, random_key, net, net_state, player, policy_fn, policy_opp_fn):
    gamestate = jax.jit(env.init)()
    step_fn = jax.jit(env.step)
    total_reward = 0.0
    done = jnp.array(False)

    if player == 1:
        random_key, subkey = jax.random.split(random_key)
        a = policy_opp_fn(net, net_state, gamestate, subkey)
        gamestate = step_fn(gamestate, a)
        done = gamestate.terminated
        total_reward += gamestate.rewards[player]

    def cond_fn(val):
        *_, done = val
        return ~done

    def body_fn(val):
        gamestate, random_key, total_reward, done = val
        random_key, subkey = jax.random.split(random_key)
        a = policy_fn(net, net_state, gamestate, subkey)

        gamestate = step_fn(gamestate, a)
        total_reward += gamestate.rewards[player] * (1 - done)
        done = gamestate.terminated | done

        random_key, subkey = jax.random.split(random_key)
        a = policy_opp_fn(net, net_state, gamestate, subkey)

        gamestate = step_fn(gamestate, a)
        total_reward += gamestate.rewards[player] * (1 - done)
        done = gamestate.terminated | done

        return gamestate, random_key, total_reward, done

    _, _, total_reward, _ = jax.lax.while_loop(cond_fn, body_fn, (gamestate, random_key, total_reward, done))
    return total_reward


def batch_play_against_policy(
    env,
    states_batch,
    random_key,
    net,
    net_state,
    net_opp,
    net_opp_state,
    vmap_policy_fn,
    vmap_policy_opp_fn,
):
    batch_size = states_batch.current_player.shape[0]
    vmap_step_fn = jax.vmap(env.step)

    root_players = states_batch.current_player
    batch_indices = jnp.arange(batch_size)

    total_rewards = jnp.zeros(batch_size)
    dones = states_batch.terminated

    def play_ply(carry, policy_fn, net, net_state):
        gs, key, rewards, finished = carry

        all_keys = jax.random.split(key, 1 + batch_size)
        policy_keys = all_keys[1:]

        actions = policy_fn(net, net_state, gs, policy_keys)

        next_gs = vmap_step_fn(gs, actions)

        root_perspective_rewards = next_gs.rewards[batch_indices, root_players]
        next_rewards = rewards + root_perspective_rewards * (~finished)
        next_finished = finished | next_gs.terminated

        return next_gs, all_keys[0], next_rewards, next_finished

    def body_fn(carry, _):
        carry = play_ply(carry, vmap_policy_fn, net, net_state)
        carry = play_ply(carry, vmap_policy_opp_fn, net_opp, net_opp_state)
        return carry, None

    initial_carry = (states_batch, random_key, total_rewards, dones)

    # Execute the 2-ply scan loop
    (final_gamestates, _, total_rewards, _), _ = jax.lax.scan(body_fn, initial_carry, None, length=env.max_depth // 2)

    return total_rewards


@eqx.filter_jit
def custom_eval(
    env,
    net,
    net_state,
    net_opp,
    net_opp_state,
    states,
    random_key,
    vmap_policy_fn,
    vmap_opp_policy_fn,
):
    key1, key2 = jax.random.split(random_key)
    rewards_1 = batch_play_against_policy(
        env,
        states,
        key1,
        net,
        net_state,
        net_opp,
        net_opp_state,
        vmap_policy_fn=vmap_policy_fn,
        vmap_policy_opp_fn=vmap_opp_policy_fn,
    )

    rewards_2 = batch_play_against_policy(
        env,
        states,
        key2,
        net_opp,
        net_opp_state,
        net,
        net_state,
        vmap_policy_fn=vmap_opp_policy_fn,
        vmap_policy_opp_fn=vmap_policy_fn,
    )
    return jnp.array([rewards_1.mean(), -rewards_2.mean()])


@eqx.filter_jit
def mcts_eval(
    env,
    net,
    net_state,
    n_games,
    random_key,
    vmap_policy_fn,
    n_sim,
):
    mcts_policy, vmap_mcts_policy = get_mcts_policy(env, n_sim)
    states = jax.jit(env.init)()
    states = jax.tree.map(lambda x: x[None].repeat(n_games, axis=0), states)
    return custom_eval(
        env,
        net,
        net_state,
        None,
        None,
        states,
        random_key,
        vmap_policy_fn=vmap_policy_fn,
        vmap_opp_policy_fn=vmap_mcts_policy,
    )


@eqx.filter_jit
def random_eval(env, net, net_state, n_games, random_key, vmap_policy_fn):
    random_policy, vmap_random_policy = get_random_policy(env)
    states = jax.jit(env.init)()
    states = jax.tree.map(lambda x: x[None].repeat(n_games, axis=0), states)
    return custom_eval(
        env,
        net,
        net_state,
        None,
        None,
        states,
        random_key,
        vmap_policy_fn=vmap_policy_fn,
        vmap_opp_policy_fn=vmap_random_policy,
    )
