import equinox as eqx
import jax
import jax.numpy as jnp

from avi.networks.layers import MixedPrecisionConv2d, MixedPrecisionLinear


class DenseResNetBlock(eqx.Module):
    layers: list[eqx.Module]
    layers_norm: list[eqx.Module]
    activation: callable

    def __init__(self, key, depth, width_size, activation, dtype):
        keys = jax.random.split(key, depth)
        self.layers = []

        self.layers_norm = []

        if dtype == jnp.bfloat16:
            Linear = MixedPrecisionLinear
        else:
            Linear = eqx.nn.Linear

        for i in range(depth):
            layer = Linear(width_size, width_size, key=keys[i], dtype=jnp.float32)
            layer_norm = eqx.nn.LayerNorm(width_size, dtype=jnp.float32)
            self.layers.append(layer)
            self.layers_norm.append(layer_norm)

        self.activation = activation

    def __call__(self, x):
        identity = x
        for layer, layer_norm in zip(self.layers, self.layers_norm):
            x = layer(x)
            x = layer_norm(x)
            x = self.activation(x)

        return x + identity


class DenseResNet(eqx.Module):
    input_layer: eqx.Module
    blocks: list[DenseResNetBlock]
    output_layer: eqx.Module
    activation: callable

    def __init__(self, key, in_size, out_size, depth, width_size, n_blocks, activation, dtype):
        keys = jax.random.split(key, n_blocks + 2)

        if dtype == jnp.bfloat16:
            Linear = MixedPrecisionLinear
        else:
            Linear = eqx.nn.Linear

        self.input_layer = Linear(in_size, width_size, key=keys[0], dtype=jnp.float32)

        self.blocks = []
        for i in range(n_blocks):
            block = DenseResNetBlock(keys[i + 1], depth, width_size, activation, dtype)
            self.blocks.append(block)

        self.output_layer = Linear(width_size, out_size, key=keys[-1], dtype=jnp.float32)

        self.activation = activation

    def __call__(self, x):
        x = self.input_layer(x)
        x = self.activation(x)

        for block in self.blocks:
            x = block(x)

        x = self.output_layer(x)
        return x


class ConvResNetBlock(eqx.Module):
    layers: list[eqx.Module]
    layers_norm: list[eqx.Module]
    activation: callable

    def __init__(self, key, depth, channels, kernel_size, activation, dtype):
        keys = jax.random.split(key, depth)
        self.layers = []
        self.layers_norm = []
        if dtype == jnp.bfloat16:
            Conv2d = MixedPrecisionConv2d
        else:
            Conv2d = eqx.nn.Conv2d

        for i in range(depth):
            layer = Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                padding="SAME",
                key=keys[i],
                dtype=jnp.float32,
            )

            layer_norm = eqx.nn.GroupNorm(1, channels, dtype=dtype)
            self.layers.append(layer)
            self.layers_norm.append(layer_norm)

        self.activation = activation

    def __call__(self, x):
        identity = x

        for layer, norm in zip(self.layers[:-1], self.layers_norm[:-1]):
            x = layer(x)
            x = norm(x)
            x = self.activation(x)

        x = self.layers[-1](x)
        x = self.layers_norm[-1](x)
        x = self.activation(identity + x)
        return x


class ConvResNet(eqx.Module):
    input_layer: eqx.Module
    blocks: list[ConvResNetBlock]
    output_layer: eqx.Module
    activation: callable
    layer_norm_in: eqx.Module
    layer_norm_out: eqx.Module

    def __init__(
        self,
        key,
        in_channels,
        out_channels,
        depth,
        hidden_channels,
        n_blocks,
        activation,
        kernel_size,
        pre_norm,
        dtype,
    ):
        keys = jax.random.split(key, n_blocks + 2)
        if dtype == jnp.bfloat16:
            Conv2d = MixedPrecisionConv2d
        else:
            Conv2d = eqx.nn.Conv2d

        self.input_layer = Conv2d(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            padding="SAME",
            key=keys[0],
            dtype=jnp.float32,
        )

        self.blocks = []
        for i in range(n_blocks):
            block = ConvResNetBlock(keys[i + 1], depth, hidden_channels, kernel_size, activation, dtype)
            self.blocks.append(block)

        self.output_layer = Conv2d(
            in_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding="SAME",
            key=keys[-1],
            dtype=jnp.float32,
        )

        self.activation = activation

        self.layer_norm_in = eqx.nn.GroupNorm(1, hidden_channels, dtype=jnp.float32)
        self.layer_norm_out = eqx.nn.GroupNorm(1, out_channels, dtype=jnp.float32)

    def __call__(self, x):
        # x is expected to be of shape: (C,H,W)
        x = self.input_layer(x)
        x = self.layer_norm_in(x)
        x = self.activation(x)

        for block in self.blocks:
            x = block(x)

        x = self.output_layer(x)
        x = self.layer_norm_out(x)
        x = self.activation(x)
        return x
