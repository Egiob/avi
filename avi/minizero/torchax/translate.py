"""Torch-to-Equinox weight translation proof for MiniZero networks."""

import equinox as eqx
import jax
import jax.numpy as jnp
import torch


def _path_to_pt_key(path):
    parts = []
    for part in path:
        if isinstance(part, jax.tree_util.GetAttrKey):
            parts.append(part.name)
        elif isinstance(part, jax.tree_util.SequenceKey):
            parts.append(str(part.idx))
        elif isinstance(part, jax.tree_util.DictKey):
            parts.append(str(part.key))
    if parts and parts[0] == "backbone":
        parts = parts[1:]
    return ".".join(parts)


def load_pt_to_equinox(pt_path, eqx_model, eqx_state):
    """Load a TorchScript MiniZero checkpoint into an Equinox template."""
    pt_model = torch.jit.load(pt_path, map_location="cpu")
    pt_state_dict = {key: value.detach().cpu().numpy() for key, value in pt_model.state_dict().items()}

    def map_weights(path, leaf):
        if not eqx.is_array(leaf):
            return leaf
        pt_key = _path_to_pt_key(path)
        if pt_key not in pt_state_dict:
            return leaf
        pt_array = jnp.array(pt_state_dict[pt_key])
        return pt_array.reshape(leaf.shape) if pt_array.shape != leaf.shape else pt_array

    new_model = jax.tree_util.tree_map_with_path(map_weights, eqx_model)
    new_state = eqx_state
    state_index_leaves = jax.tree_util.tree_leaves_with_path(
        new_model, is_leaf=lambda value: isinstance(value, eqx.nn.StateIndex)
    )

    for path, leaf in state_index_leaves:
        if not isinstance(leaf, eqx.nn.StateIndex):
            continue
        parent_key = _path_to_pt_key(path[:-1])
        old_value = new_state.get(leaf)
        if isinstance(old_value, tuple) and len(old_value) == 2:
            mean_key = f"{parent_key}.running_mean"
            var_key = f"{parent_key}.running_var"
            if mean_key in pt_state_dict and var_key in pt_state_dict:
                new_state = new_state.set(
                    leaf,
                    (jnp.array(pt_state_dict[mean_key]), jnp.array(pt_state_dict[var_key])),
                )
        elif jnp.ndim(old_value) == 0:
            count_key = f"{parent_key}.num_batches_tracked"
            if count_key in pt_state_dict:
                new_state = new_state.set(leaf, (old_value * 0) + int(pt_state_dict[count_key].item()))

    return new_model, new_state


__all__ = ["load_pt_to_equinox"]
