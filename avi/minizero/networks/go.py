"""Go-specific MiniZero input and output conventions."""

import equinox as eqx
import jax.numpy as jnp

from avi.minizero.networks.base import AlphaZeroBackbone


class AlphaZeroNetwork(eqx.Module):
    game_name: str = eqx.field(static=True)
    backbone: AlphaZeroBackbone

    def __init__(
        self,
        game_name,
        num_input_channels,
        input_channel_height,
        input_channel_width,
        num_hidden_channels,
        hidden_channel_height,
        hidden_channel_width,
        num_blocks,
        action_size,
        num_value_hidden_channels,
        discrete_value_size,
        key,
        precision="bfloat16",
    ):
        if discrete_value_size != 1:
            raise NotImplementedError("Only scalar MiniZero values are supported")
        self.game_name = game_name
        self.backbone = AlphaZeroBackbone(
            num_input_channels,
            input_channel_height,
            input_channel_width,
            num_hidden_channels,
            num_blocks,
            action_size,
            num_value_hidden_channels,
            key,
            precision,
        )

    def __call__(self, state, nn_state):
        return self.forward(state.observation, nn_state)

    def forward(self, x, nn_state):
        current_player = x[0, 0, -1]
        x = jnp.flip(x, axis=0).transpose(2, 0, 1)
        policy, value, nn_state = self.backbone(x, nn_state)

        spatial_policy = jnp.flip(policy[:-1].reshape(9, 9), axis=0)
        policy = jnp.concatenate([spatial_policy.reshape(-1), policy[-1:]])
        value = jnp.where(current_player == 0.0, value, -value)
        return (policy, value), nn_state


__all__ = ["AlphaZeroNetwork"]
