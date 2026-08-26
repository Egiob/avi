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


def load_from_torch(torch_ckpt):
    network = AlphaZeroNetwork(
        game_name="go9x9",
        num_input_channels=18,
        input_channel_height=9,
        input_channel_width=9,
        num_hidden_channels=256,
        hidden_channel_height=9,
        hidden_channel_width=9,
        num_blocks=3,
        action_size=82,
        num_value_hidden_channels=256,
        discrete_value_size=1,
    )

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

        # Channel -1 in pgx is 0 for Black, 1 for White.
        cp = obs[0, 0, 0, -1]

        obs = jnp.flip(obs, axis=1)

        obs = obs.transpose(0, 3, 1, 2)  # NHWC to NCHW
        out = self.jax_fn(self.weights, (obs,))

        policy = out["policy_logit"]  # shape (B, 82)
        batch_size = policy.shape[0]
        board_size = 9

        # Separate the 9x9 spatial grid from the 1 pass action
        spatial_policy = policy[:, :-1].reshape(batch_size, board_size, board_size)
        pass_policy = policy[:, -1:]

        # Flip the spatial policy back to Pgx's top-down layout
        spatial_policy = jnp.flip(spatial_policy, axis=1)

        # Flatten and re-append the pass action
        out["policy_logit"] = jnp.concatenate([spatial_policy.reshape(batch_size, -1), pass_policy], axis=1)

        if squeeze_first_dim:
            out["policy_logit"] = out["policy_logit"][0]
            out["value"] = out["value"][0]

        value = out["value"].squeeze(axis=-1)

        value = jnp.where(cp == 0.0, value, -value)

        return (out["policy_logit"], value), nn_state
