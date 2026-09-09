"""
Triton-kernels version of the AlphaZero logic, for faster execution on GPUs.
"""

import math

import jax
import jax.numpy as jnp

KERNELS_AVAILABLE = False

try:
    import jax_triton
    import triton
    import triton.language as tl

    KERNELS_AVAILABLE = True

    @triton.jit
    def alphazero_select_kernel(
        node_visits_ptr,
        node_values_ptr,
        node_terminated_ptr,
        children_rewards_ptr,
        children_discounts_ptr,
        children_values_ptr,
        children_visits_ptr,
        children_prior_logits_ptr,
        children_index_ptr,
        noise_ptr,  # [B, A] tensor for tie-breaking
        out_parent_node_ptr,
        out_action_ptr,
        pb_c_init: tl.constexpr,
        pb_c_base: tl.constexpr,
        num_nodes: tl.constexpr,
        num_actions: tl.constexpr,
        BLOCK_A: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch_stride = num_nodes * num_actions

        action_offsets = tl.arange(0, BLOCK_A)
        action_mask = action_offsets < num_actions

        # Load tie-breaker noise for this specific environment
        noise = tl.load(noise_ptr + pid * num_actions + action_offsets, mask=action_mask, other=0.0)

        curr_node = 0
        next_node = 0

        while next_node > -1:
            # --- A. Load Parent Data ---
            p_visits = tl.load(node_visits_ptr + pid * num_nodes + curr_node)
            p_val = tl.load(node_values_ptr + pid * num_nodes + curr_node)

            # --- B. Load Children Data ---
            n_off = pid * batch_stride + curr_node * num_actions

            c_rew = tl.load(
                children_rewards_ptr + n_off + action_offsets,
                mask=action_mask,
                other=0.0,
            )
            c_disc = tl.load(
                children_discounts_ptr + n_off + action_offsets,
                mask=action_mask,
                other=0.0,
            )
            c_val = tl.load(
                children_values_ptr + n_off + action_offsets,
                mask=action_mask,
                other=0.0,
            )
            c_vis = tl.load(
                children_visits_ptr + n_off + action_offsets,
                mask=action_mask,
                other=0.0,
            )
            c_log = tl.load(
                children_prior_logits_ptr + n_off + action_offsets,
                mask=action_mask,
                other=-float("inf"),
            )
            # --- C. Softmax of Priors ---
            # 1. Mask out invalid actions before finding max
            safe_logits = tl.where(action_mask, c_log, -float("inf"))
            max_log = tl.max(safe_logits, axis=0)
            # 2. Compute exp and sum
            exp_log = tl.exp(c_log - max_log)
            sum_exp = tl.sum(tl.where(action_mask & (c_log > -float("inf")), exp_log, 0.0), axis=0)
            prior_probs = exp_log / sum_exp

            # --- D. Q-Transform (Min-Max Normalization) ---
            qvalues = c_rew + c_disc * c_val

            safe_qvalues = tl.where(c_vis > 0, qvalues, p_val)
            min_safe_q = tl.min(tl.where(action_mask, safe_qvalues, float("inf")), axis=0)
            max_safe_q = tl.max(tl.where(action_mask, safe_qvalues, -float("inf")), axis=0)
            min_value = tl.minimum(p_val, min_safe_q)
            max_value = tl.maximum(p_val, max_safe_q)
            completed_q = tl.where(c_vis > 0, qvalues, min_value)
            normalized_q = (completed_q - min_value) / tl.maximum(max_value - min_value, 1e-8)

            # --- E. Policy Score Calculation ---
            pb_c = pb_c_init + tl.log((p_visits + pb_c_base + 1.0) / pb_c_base)
            policy_score = tl.sqrt(p_visits) * pb_c * prior_probs / (c_vis + 1.0)

            # --- F. Total Score & Masking ---
            q_total = normalized_q + policy_score + noise

            # Logit > -inf means the action is valid/legal
            valid_action = c_log > -float("inf")
            q_total = tl.where(action_mask & valid_action, q_total, -float("inf"))

            # --- G. Select Best Action ---
            best_action = tl.argmax(q_total, axis=0)
            next_node = tl.load(children_index_ptr + n_off + best_action)

            # Stop when reaching an unexpanded edge OR when the best child is
            # already a true terminal game state.
            if next_node == -1:
                tl.store(out_parent_node_ptr + pid, curr_node)
                tl.store(out_action_ptr + pid, best_action)
            else:
                child_term = tl.load(node_terminated_ptr + pid * num_nodes + next_node)
                if child_term != 0:
                    tl.store(out_parent_node_ptr + pid, curr_node)
                    tl.store(out_action_ptr + pid, best_action)
                    next_node = -1

            curr_node = next_node

    def batched_mcts_select(rng_key, tree, pb_c_init, pb_c_base):
        batch_size, num_nodes, num_actions = tree.children_values.shape

        BLOCK_A = 2 ** math.ceil(math.log2(num_actions)) if num_actions > 0 else 1

        # Generate the tiny tie-breaking noise array [Batch, Actions] directly in JAX
        noise = jax.random.uniform(rng_key, (batch_size, num_actions)) * 1e-7

        out_parent = jax.ShapeDtypeStruct((batch_size,), jnp.int32)
        out_action = jax.ShapeDtypeStruct((batch_size,), jnp.int32)

        # Cast to float32 explicitly as required by Triton ops
        out_nodes, out_acts = jax_triton.triton_call(
            tree.node_visits.astype(jnp.float32),
            tree.node_values.astype(jnp.float32),
            tree.node_terminated.astype(jnp.int8),
            tree.children_rewards.astype(jnp.float32),
            tree.children_discounts.astype(jnp.float32),
            tree.children_values.astype(jnp.float32),
            tree.children_visits.astype(jnp.float32),
            tree.children_prior_logits.astype(jnp.float32),
            tree.children_index,
            noise,
            kernel=alphazero_select_kernel,
            out_shape=(out_parent, out_action),
            grid=(batch_size,),
            pb_c_init=float(pb_c_init),
            pb_c_base=float(pb_c_base),
            num_nodes=num_nodes,
            num_actions=num_actions,
            BLOCK_A=BLOCK_A,
        )

        return out_nodes, out_acts

    # --- 1. The Triton Backup Extractor Kernel ---
    @triton.jit
    def backup_trajectory_kernel(
        parents_ptr,
        action_from_parent_ptr,
        node_visits_ptr,
        node_values_ptr,
        children_rewards_ptr,
        children_discounts_ptr,
        leaf_index_ptr,
        leaf_value_ptr,
        # Outputs (The trajectory updates)
        out_nodes_ptr,
        out_actions_ptr,
        out_new_node_values_ptr,
        out_new_node_visits_ptr,
        out_new_leaf_values_ptr,
        # Constants
        num_nodes: tl.constexpr,
        num_actions: tl.constexpr,
        max_depth: tl.constexpr,
    ):
        pid = tl.program_id(0)

        # Load starting position for this environment
        curr_node = tl.load(leaf_index_ptr + pid)
        curr_val = tl.load(leaf_value_ptr + pid)

        depth = 0

        # Climb the tree dynamically, entirely on-chip
        while (curr_node != 0) and (depth < max_depth):
            # 1. Fetch parent and action taken
            parent = tl.load(parents_ptr + pid * num_nodes + curr_node)
            action = tl.load(action_from_parent_ptr + pid * num_nodes + curr_node)

            # 2. Fetch reward and discount
            edge_offset = pid * num_nodes * num_actions + parent * num_actions + action
            rew = tl.load(children_rewards_ptr + edge_offset)
            disc = tl.load(children_discounts_ptr + edge_offset)

            # 3. Compute Bellman backup value
            curr_val = rew + disc * curr_val

            # 4. Fetch parent stats
            count = tl.load(node_visits_ptr + pid * num_nodes + parent)
            old_val = tl.load(node_values_ptr + pid * num_nodes + parent)

            # 5. Compute new parent values
            new_val = (old_val * count + curr_val) / (count + 1.0)
            new_count = count + 1

            # 6. STORE UPDATES TO TRAJECTORY BUFFER
            out_offset = pid * max_depth + depth
            tl.store(out_nodes_ptr + out_offset, parent)
            tl.store(out_actions_ptr + out_offset, action)
            tl.store(out_new_node_values_ptr + out_offset, new_val)
            tl.store(out_new_node_visits_ptr + out_offset, new_count)

            if depth == 0:
                tl.store(out_new_leaf_values_ptr + out_offset, tl.load(leaf_value_ptr + pid))
            else:
                tl.store(
                    out_new_leaf_values_ptr + out_offset,
                    tl.load(out_new_node_values_ptr + pid * max_depth + (depth - 1)),
                )

            depth += 1
            curr_node = parent

        # Pad remaining depths with num_nodes/num_actions to trigger mode='drop' perfectly in JAX without jnp.where
        while depth < max_depth:
            out_offset = pid * max_depth + depth
            tl.store(out_nodes_ptr + out_offset, num_nodes)
            tl.store(out_actions_ptr + out_offset, num_actions)
            depth += 1

    def batched_mcts_backup(tree, leaf_indices, leaf_values, max_depth=100):
        batch_size, num_nodes, num_actions = tree.children_rewards.shape

        # Allocate buffers for the trajectory
        shape = jax.ShapeDtypeStruct((batch_size, max_depth), jnp.int32)
        f_shape = jax.ShapeDtypeStruct((batch_size, max_depth), jnp.float32)

        nodes, actions, new_n_vals, new_n_visits, new_c_vals = jax_triton.triton_call(
            tree.parents,
            tree.action_from_parent,
            tree.node_visits,
            tree.node_values,
            tree.children_rewards,
            tree.children_discounts,
            leaf_indices,
            leaf_values,
            kernel=backup_trajectory_kernel,
            out_shape=(shape, shape, f_shape, shape, f_shape),
            grid=(batch_size,),
            num_nodes=num_nodes,
            num_actions=num_actions,
            max_depth=max_depth,
        )

        # --- 3. APPLY UPDATES IN ONE MASSIVE VECTORIZED SCATTER ---
        # Mask out untouched depth levels (they remain padded with uninitialized values, but nodes will be safe)
        # Triton buffers initialized dynamically, so we use depth bounds
        batch_idx = jnp.arange(batch_size)[:, None]

        # Safely apply the updates to the tree arrays
        # JAX XLA will fuse these .at[].set() into highly optimized in-place writes!
        tree = tree._replace(
            node_values=tree.node_values.at[batch_idx, nodes].set(new_n_vals, mode="drop"),
            node_visits=tree.node_visits.at[batch_idx, nodes].set(new_n_visits, mode="drop"),
            children_values=tree.children_values.at[batch_idx, nodes, actions].set(new_c_vals, mode="drop"),
            # Assuming children_visits just adds 1 per backup step
            children_visits=tree.children_visits.at[batch_idx, nodes, actions].add(1, mode="drop"),
        )

        return tree

except ImportError:
    print("triton/jax_triton import failed, falling back to non-kernel implementations.")

    # mock the function names so that the rest of the code can run without modification
    def batched_mcts_select(*args, **kwargs):
        raise NotImplementedError("Triton kernels not available")

    def batched_mcts_backup(*args, **kwargs):
        raise NotImplementedError("Triton kernels not available")
