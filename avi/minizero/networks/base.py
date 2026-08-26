"""Shared Equinox implementation of the MiniZero AlphaZero network."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp

from avi.networks.layers import MixedPrecisionConv2d, MixedPrecisionLinear


class ResidualBlock(eqx.Module):
    conv1: MixedPrecisionConv2d
    bn1: eqx.nn.BatchNorm
    conv2: MixedPrecisionConv2d
    bn2: eqx.nn.BatchNorm

    def __init__(self, channels, key, precision="bfloat16"):
        key1, key2 = jax.random.split(key)
        conv = eqx.nn.Conv2d if precision == "float32" else MixedPrecisionConv2d
        self.conv1 = conv(channels, channels, kernel_size=3, padding=1, key=key1, dtype=jnp.float32)
        self.bn1 = eqx.nn.BatchNorm(channels, axis_name="batch", mode="batch", dtype=jnp.float32)
        self.conv2 = conv(channels, channels, kernel_size=3, padding=1, key=key2, dtype=jnp.float32)
        self.bn2 = eqx.nn.BatchNorm(channels, axis_name="batch", mode="batch", dtype=jnp.float32)

    def __call__(self, x, state):
        residual = x
        x, state = self.conv1(x), state
        x, state = self.bn1(x, state)
        x = jax.nn.relu(x)
        x, state = self.conv2(x), state
        x, state = self.bn2(x, state)
        return jax.nn.relu(residual + x), state


class PolicyHead(eqx.Module):
    conv: MixedPrecisionConv2d
    bn: eqx.nn.BatchNorm
    fc: MixedPrecisionLinear

    def __init__(self, channels, height, width, action_size, key, precision="bfloat16"):
        key1, key2 = jax.random.split(key)
        output_channels = math.ceil(action_size / (height * width))
        conv = eqx.nn.Conv2d if precision == "float32" else MixedPrecisionConv2d
        linear = eqx.nn.Linear if precision == "float32" else MixedPrecisionLinear
        self.conv = conv(channels, output_channels, kernel_size=1, key=key1, dtype=jnp.float32)
        self.bn = eqx.nn.BatchNorm(output_channels, axis_name="batch", mode="batch", dtype=jnp.float32)
        self.fc = linear(output_channels * height * width, action_size, key=key2, dtype=jnp.float32)

    def __call__(self, x, state):
        x = self.conv(x)
        x, state = self.bn(x, state)
        x = jax.nn.relu(x).reshape(-1)
        return self.fc(x), state


class ValueHead(eqx.Module):
    conv: MixedPrecisionConv2d
    bn: eqx.nn.BatchNorm
    fc1: MixedPrecisionLinear
    fc2: MixedPrecisionLinear

    def __init__(self, channels, height, width, hidden_channels, key, precision="bfloat16"):
        key1, key2, key3 = jax.random.split(key, 3)
        conv = eqx.nn.Conv2d if precision == "float32" else MixedPrecisionConv2d
        linear = eqx.nn.Linear if precision == "float32" else MixedPrecisionLinear
        self.conv = conv(channels, 1, kernel_size=1, key=key1, dtype=jnp.float32)
        self.bn = eqx.nn.BatchNorm(1, axis_name="batch", mode="batch", dtype=jnp.float32)
        self.fc1 = linear(height * width, hidden_channels, key=key2, dtype=jnp.float32)
        self.fc2 = linear(hidden_channels, 1, key=key3, dtype=jnp.float32)

    def __call__(self, x, state):
        x = self.conv(x)
        x, state = self.bn(x, state)
        x = jax.nn.relu(x).reshape(-1)
        x = jax.nn.relu(self.fc1(x))
        return jax.nn.tanh(self.fc2(x)), state


class AlphaZeroBackbone(eqx.Module):
    conv: MixedPrecisionConv2d
    bn: eqx.nn.BatchNorm
    residual_blocks: tuple
    policy: PolicyHead
    value: ValueHead

    def __init__(
        self,
        input_channels,
        height,
        width,
        hidden_channels,
        blocks,
        action_size,
        value_hidden_channels,
        key,
        precision="bfloat16",
    ):
        key0, key1, key2, key3 = jax.random.split(key, 4)
        conv = eqx.nn.Conv2d if precision == "float32" else MixedPrecisionConv2d
        self.conv = conv(input_channels, hidden_channels, kernel_size=3, padding=1, key=key0, dtype=jnp.float32)
        self.bn = eqx.nn.BatchNorm(hidden_channels, axis_name="batch", mode="batch", dtype=jnp.float32)
        self.residual_blocks = tuple(
            ResidualBlock(hidden_channels, block_key, precision) for block_key in jax.random.split(key1, blocks)
        )
        self.policy = PolicyHead(hidden_channels, height, width, action_size, key2, precision)
        self.value = ValueHead(hidden_channels, height, width, value_hidden_channels, key3, precision)

    def __call__(self, x, state):
        x = self.conv(x)
        x, state = self.bn(x, state)
        x = jax.nn.relu(x)
        for block in self.residual_blocks:
            x, state = block(x, state)
        policy, state = self.policy(x, state)
        value, state = self.value(x, state)
        return policy, value.squeeze(), state


__all__ = ["AlphaZeroBackbone"]
