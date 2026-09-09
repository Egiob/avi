"""
MCTS core logic largely mimicking github.com/google-deepmind/mctx
"""

import functools as ft
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from avi.algorithms.kernels import KERNELS_AVAILABLE, batched_mcts_backup, batched_mcts_select

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1
SMALL = 1e-9
BIG = 1e9


class Tree(NamedTuple):
    node_visits: jax.Array  # [B, N]
    raw_values: jax.Array  # [B, N]
    node_values: jax.Array  # [B, N]
    node_terminated: jax.Array  # [B, N] (0/1 int)
    parents: jax.Array  # [B, N]
    action_from_parent: jax.Array  # [B, N]
    children_index: jax.Array  # [B, N, num_actions]
    children_prior_logits: jax.Array  # [B, N, num_actions]
    children_visits: jax.Array  # [B, N, num_actions]
    children_rewards: jax.Array  # [B, N, num_actions]
    children_discounts: jax.Array  # [B, N, num_actions]
    children_values: jax.Array  # [B, N, num_actions]
    embeddings: Any  # [B, N, ...]


def qtransform_by_parent_and_siblings(tree, node_idx, epsilon=1e-8):
    qvalues = tree.children_rewards[node_idx] + tree.children_discounts[node_idx] * tree.children_values[node_idx]
    visit_counts = tree.children_visits[node_idx]
    node_value = tree.node_values[node_idx]
    safe_qvalues = jnp.where(visit_counts > 0, qvalues, node_value)

    min_value = jnp.minimum(node_value, jnp.min(safe_qvalues, axis=-1))
    max_value = jnp.maximum(node_value, jnp.max(safe_qvalues, axis=-1))

    completed_by_min = jnp.where(visit_counts > 0, qvalues, min_value)
    normalized = (completed_by_min - min_value) / (jnp.maximum(max_value - min_value, epsilon))

    return normalized


def simulate(random_key, tree, pb_c_init, pb_c_base):
    def select_action(tree, node_idx, random_key):
        visit_counts = tree.children_visits[node_idx]
        node_visit = tree.node_visits[node_idx]
        pb_c = pb_c_init + jnp.log((node_visit + pb_c_base + 1.0) / pb_c_base)
        prior_logits = tree.children_prior_logits[node_idx]
        action_mask = prior_logits > -BIG
        prior_probs = jax.nn.softmax(prior_logits, axis=-1)
        policy_score = jnp.sqrt(node_visit) * pb_c * prior_probs / (visit_counts + 1)
        value_score = qtransform_by_parent_and_siblings(tree, node_idx)

        node_noise_score = 1e-7 * jax.random.uniform(random_key, (prior_logits.shape[-1],))
        q_values = value_score + policy_score + node_noise_score
        q_values = jnp.where(action_mask, q_values, -jnp.inf)
        action = jnp.argmax(q_values, axis=-1).astype(jnp.int32)
        return action

    def cond_fun(val):
        *_, is_continuing = val
        return is_continuing

    def body_fun(val):
        random_key, _, action, node_idx, is_continuing = val
        random_key, subkey = jax.random.split(random_key)
        action = select_action(tree, node_idx, subkey)

        next_node_idx = tree.children_index[node_idx, action]

        safe_next = jnp.maximum(next_node_idx, 0)
        child_is_terminal = (next_node_idx != UNVISITED) & (tree.node_terminated[safe_next] != 0)
        is_continuing = (next_node_idx != UNVISITED) & (~child_is_terminal)
        return random_key, node_idx, action, next_node_idx, is_continuing

    _, node_idx, action, _, _ = jax.lax.while_loop(
        cond_fun,
        body_fun,
        (
            random_key,
            jnp.array(NO_PARENT, dtype=jnp.int32),
            jnp.array(NO_PARENT, dtype=jnp.int32),
            jnp.array(ROOT_INDEX, dtype=jnp.int32),
            jnp.array(True, dtype=bool),
        ),
    )
    return node_idx, action


def expand(tree, parent_index, action, next_node_index, env, net, net_state, value_net=None, value_net_state=None):
    batch_size = tree.node_values.shape[0]
    batch_range = jnp.arange(batch_size)

    # Retrieve states for nodes to be evaluated.
    embedding = jax.tree.map(lambda x: x[batch_range, parent_index], tree.embeddings)

    state = embedding
    current_player = state.current_player
    state = jax.vmap(env.step)(state, action)

    ((logits, values), _) = jax.vmap(net.forward, in_axes=(0, None))(state.observation, net_state)

    if value_net is not None:
        (_, values), _ = jax.vmap(value_net.forward, in_axes=(0, None))(state.observation, value_net_state)

    # mask invalid actions
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    logits = jnp.where(state.legal_action_mask, logits, -BIG)

    rewards = state.rewards[batch_range, current_player]
    values = jnp.where(state.terminated, 0.0, values)
    discount = -1.0 * jnp.ones_like(values)
    discount = jnp.where(state.terminated, 0.0, discount)

    tree = update_tree_node(tree, next_node_index, logits, values, state)

    # Return updated tree topology.
    return tree._replace(
        children_index=batch_update(tree.children_index, next_node_index, parent_index, action),
        children_rewards=batch_update(tree.children_rewards, rewards, parent_index, action),
        children_discounts=batch_update(tree.children_discounts, discount, parent_index, action),
        parents=batch_update(tree.parents, parent_index, next_node_index),
        action_from_parent=batch_update(tree.action_from_parent, action, next_node_index),
    )


def backward(tree, leaf_index):
    def cond_fun(loop_state):
        _, _, index = loop_state
        return index != ROOT_INDEX

    def body_fun(loop_state):
        # Here we update the value of our parent, so we start by reversing.
        tree, leaf_value, index = loop_state
        parent = tree.parents[index]
        count = tree.node_visits[parent]
        action = tree.action_from_parent[index]
        reward = tree.children_rewards[parent, action]
        leaf_value = reward + tree.children_discounts[parent, action] * leaf_value
        parent_value = (tree.node_values[parent] * count + leaf_value) / (count + 1.0)
        children_values = tree.node_values[index]
        children_counts = tree.children_visits[parent, action] + 1

        tree = tree._replace(
            node_values=update(tree.node_values, parent_value, parent),
            node_visits=update(tree.node_visits, count + 1, parent),
            children_values=update(tree.children_values, children_values, parent, action),
            children_visits=update(tree.children_visits, children_counts, parent, action),
        )

        return tree, leaf_value, parent

    leaf_index = jnp.asarray(leaf_index, dtype=jnp.int32)
    loop_state = (tree, tree.node_values[leaf_index], leaf_index)
    tree, _, _ = jax.lax.while_loop(cond_fun, body_fun, loop_state)

    return tree


def update(x, vals, *indices):
    return x.at[indices].set(vals)


batch_update = jax.vmap(update)


def update_tree_node(tree, node_index, prior_logits, value, embedding):
    batch_size = tree.node_values.shape[0]
    batch_range = jnp.arange(batch_size)

    new_visit = tree.node_visits[batch_range, node_index] + 1
    updates = dict(
        children_prior_logits=batch_update(tree.children_prior_logits, prior_logits, node_index),
        raw_values=batch_update(tree.raw_values, value, node_index),
        node_values=batch_update(tree.node_values, value, node_index),
        node_terminated=batch_update(tree.node_terminated, embedding.terminated.astype(jnp.int8), node_index),
        node_visits=batch_update(tree.node_visits, new_visit, node_index),
        embeddings=jax.tree.map(lambda t, s: batch_update(t, s, node_index), tree.embeddings, embedding),
    )

    return tree._replace(**updates)


def az_policy(
    net,
    net_state,
    states,
    random_key,
    n_simulations,
    env,
    dirichlet_fraction=0.25,
    dirichlet_alpha=0.3,
    pb_c_init=1.25,
    pb_c_base=19652,
    temperature=1.0,
    use_simulate_kernel=False,
    use_backward_kernel=False,
    value_net=None,
    value_net_state=None,
):
    use_simulate_kernel = use_simulate_kernel and KERNELS_AVAILABLE
    use_backward_kernel = use_backward_kernel and KERNELS_AVAILABLE

    batch_size = states.terminated.shape[0]
    batch_node = (batch_size, n_simulations + 1)
    batch_node_action = (batch_size, n_simulations + 1, env.n_actions)

    def _zeros(x):
        return jnp.zeros(batch_node + x.shape[1:], dtype=x.dtype)

    # Create a new empty tree state and fill its root.
    tree = Tree(
        node_visits=jnp.zeros(batch_node, dtype=jnp.int32),
        raw_values=jnp.zeros(batch_node, dtype=jnp.float32),
        node_values=jnp.zeros(batch_node, dtype=jnp.float32),
        node_terminated=jnp.zeros(batch_node, dtype=jnp.int8),
        parents=jnp.full(batch_node, NO_PARENT, dtype=jnp.int32),
        action_from_parent=jnp.full(batch_node, NO_PARENT, dtype=jnp.int32),
        children_index=jnp.full(batch_node_action, UNVISITED, dtype=jnp.int32),
        children_prior_logits=jnp.zeros(batch_node_action, dtype=jnp.float32),
        children_values=jnp.zeros(batch_node_action, dtype=jnp.float32),
        children_visits=jnp.zeros(batch_node_action, dtype=jnp.int32),
        children_rewards=jnp.zeros(batch_node_action, dtype=jnp.float32),
        children_discounts=jnp.zeros(batch_node_action, dtype=jnp.float32),
        embeddings=jax.tree.map(_zeros, states),
    )
    root_index = jnp.full([batch_size], ROOT_INDEX)

    (logits, values), _ = jax.vmap(net.forward, in_axes=(0, None))(states.observation, net_state)
    if value_net is not None:
        (_, values), _ = jax.vmap(value_net.forward, in_axes=(0, None))(states.observation, value_net_state)

    probs = jax.nn.softmax(logits, axis=-1)

    random_key, dir_key, search_key = jax.random.split(random_key, 3)
    noise = 0.0
    if dirichlet_fraction > 0.0:
        noise = jax.random.dirichlet(
            dir_key,
            alpha=jnp.full([env.n_actions], fill_value=dirichlet_alpha),
            shape=(batch_size,),
            dtype=jnp.float32,
        )
    probs = (1 - dirichlet_fraction) * probs + dirichlet_fraction * noise
    logits = jnp.log(jnp.maximum(probs, SMALL))
    logits -= jnp.max(logits, axis=-1, keepdims=True)
    logits = jnp.where(states.legal_action_mask, logits, -BIG)

    tree = update_tree_node(tree, root_index, logits, values, states)

    batch_range = jnp.arange(batch_size, dtype=jnp.int32)

    def body_fun(sim, loop_state):
        rng_key, tree = loop_state
        rng_key, simulate_key, expand_key = jax.random.split(rng_key, 3)
        simulate_keys = jax.random.split(simulate_key, batch_size)

        if use_simulate_kernel:
            parent_index, action = batched_mcts_select(
                simulate_key,
                tree,
                pb_c_init=pb_c_init,
                pb_c_base=pb_c_base,
            )

        else:
            simulate_fn = ft.partial(simulate, pb_c_init=pb_c_init, pb_c_base=pb_c_base)
            parent_index, action = jax.vmap(simulate_fn)(simulate_keys, tree)

        next_node_index = tree.children_index[batch_range, parent_index, action]
        next_node_index = jnp.where(next_node_index == UNVISITED, sim + 1, next_node_index)
        tree = expand(tree, parent_index, action, next_node_index, env, net, net_state, value_net, value_net_state)

        if use_backward_kernel:
            leaf_values = tree.node_values[batch_range, next_node_index]
            tree = batched_mcts_backup(tree, next_node_index, leaf_values, max_depth=100)
        else:
            tree = jax.vmap(backward)(tree, next_node_index)
        loop_state = rng_key, tree
        return loop_state

    _, tree = jax.lax.fori_loop(0, n_simulations, body_fun, (search_key, tree))

    visit_counts = tree.children_visits[:, ROOT_INDEX].astype(jnp.float32)
    total_counts = jnp.sum(visit_counts, axis=-1, keepdims=True)

    legal_counts = jnp.sum(states.legal_action_mask, axis=-1, keepdims=True)
    uniform_legal_probs = states.legal_action_mask / jnp.maximum(legal_counts, 1.0)

    visit_probs = visit_counts / jnp.maximum(total_counts, 1.0)
    probs = jnp.where(total_counts > 0, visit_probs, uniform_legal_probs)

    probs = jnp.where(states.legal_action_mask, probs, 0.0)

    logits = jnp.log(jnp.maximum(probs, SMALL))
    logits /= jnp.maximum(jnp.asarray(temperature)[..., None], SMALL)

    logits = jnp.where(states.legal_action_mask, logits, -BIG)

    action = jax.random.categorical(random_key, logits).astype(jnp.int32)

    return action, probs, tree
