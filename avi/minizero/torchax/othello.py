import equinox as eqx
import jax
import jax.numpy as jnp
import torch

from avi.minizero.torchax.networks import AlphaZeroNetwork

try:
    import torchax

except ImportError:
    torchax = None
    print("Warning: torchax is not installed. Please install it to use the MiniZeroAZNet class.")


JAX_PERMUTATION_IDX = jnp.append(jnp.arange(64) ^ 56, 64)


def load_from_torch(torch_ckpt):
    network = AlphaZeroNetwork(
        game_name="othello",
        num_input_channels=4,
        input_channel_height=8,
        input_channel_width=8,
        num_hidden_channels=256,
        hidden_channel_height=8,
        hidden_channel_width=8,
        num_blocks=3,
        action_size=65,
        num_value_hidden_channels=256,
        discrete_value_size=1,
    )

    if torch_ckpt is not None:
        checkpoint = torch.jit.load(torch_ckpt, map_location="cpu")
        network.load_state_dict(checkpoint.state_dict())
        network.eval()

    with torchax.default_env():
        weights, jax_func = torchax.extract_jax(network)

    return weights, jax_func


class MiniZeroAZNet(eqx.Module):
    weights: jax.Array
    jax_fn: callable

    def __init__(self, torch_ckpt):
        self.weights, self.jax_fn = load_from_torch(torch_ckpt)

    def __call__(self, state, nn_state):
        return self.forward(state.observation, nn_state)

    def forward(self, obs, nn_state):
        obs = obs.astype(jnp.float32)

        if obs.ndim == 3:
            obs = obs[None, ...]
            squeeze_first_dim = True
        else:
            raise ValueError(f"Expected observation to have 3 dimensions, got {obs.ndim}")

        cp = obs[0, 0, 0, 3]

        obs = obs.transpose(0, 3, 1, 2)  # NHWC to NCHW
        obs = jnp.flip(obs, axis=2)
        out = self.jax_fn(self.weights, (obs,))

        if squeeze_first_dim:
            out["policy_logit"] = out["policy_logit"][0]
            out["value"] = out["value"][0]

        value = out["value"].squeeze(axis=-1)
        value = jnp.where(cp == 0.0, value, -value)
        return (out["policy_logit"][JAX_PERMUTATION_IDX], value), nn_state
