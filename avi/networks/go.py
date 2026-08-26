import equinox as eqx
import jax
import jax.numpy as jnp

from avi.networks.backbones import ConvResNet, DenseResNet
from avi.networks.layers import MixedPrecisionMLP


class AZNetDense(eqx.Module):
    body: eqx.nn.MLP
    value_head: eqx.nn.MLP
    policy_head: eqx.nn.MLP
    out_tanh: bool
    equivariant: bool

    def __init__(
        self,
        key,
        in_size,
        head_depth,
        head_width,
        body_depth,
        body_width,
        body_n_blocks,
        embed_dim,
        activation,
        n_actions,
        out_tanh=False,
        equivariant=False,
        dtype=jnp.float32,
    ):
        MLP = MixedPrecisionMLP if dtype == jnp.bfloat16 else eqx.nn.MLP
        random_key, subkey = jax.random.split(key)
        self.value_head = MLP(
            key=subkey,
            in_size=embed_dim,
            out_size=1,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=dtype,
        )
        random_key, subkey = jax.random.split(random_key)
        self.policy_head = MLP(
            key=subkey,
            in_size=embed_dim,
            out_size=n_actions,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=dtype,
        )
        random_key, subkey = jax.random.split(random_key)
        self.body = DenseResNet(
            subkey,
            in_size=in_size,
            out_size=embed_dim,
            depth=body_depth,
            width_size=body_width,
            n_blocks=body_n_blocks,
            activation=activation,
            dtype=dtype,
        )
        self.out_tanh = out_tanh
        self.equivariant = equivariant

    def __call__(self, state, nn_state):
        return self.forward(state.observation, nn_state)

    def forward(self, x, nn_state):
        out = self.body(jnp.ravel(x))
        value = self.value_head(out).squeeze(-1)
        if self.out_tanh:
            value = jnp.tanh(value)
        return (self.policy_head(out), value), nn_state


class AZNetConv(eqx.Module):
    body: eqx.nn.MLP
    value_head: eqx.nn.MLP
    policy_head: eqx.nn.MLP
    out_tanh: bool
    equivariant: bool

    def __init__(
        self,
        key,
        in_dims,
        in_channels,
        head_depth,
        head_width,
        body_depth,
        body_channels,
        body_n_blocks,
        body_kernel_size,
        embed_channels,
        activation,
        n_actions,
        out_tanh=False,
        equivariant=False,
        dtype=jnp.float32,
    ):
        if dtype == jnp.bfloat16:
            MLP = MixedPrecisionMLP
        else:
            MLP = eqx.nn.MLP
        random_key, subkey = jax.random.split(key)
        self.value_head = MLP(
            key=subkey,
            in_size=in_dims[0] * in_dims[1] * embed_channels,
            out_size=1,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=jnp.float32,
        )
        random_key, subkey = jax.random.split(random_key)
        self.policy_head = MLP(
            key=subkey,
            in_size=in_dims[0] * in_dims[1] * embed_channels,
            out_size=n_actions,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=jnp.float32,
        )

        random_key, subkey = jax.random.split(random_key)
        self.body = ConvResNet(
            subkey,
            in_channels=in_channels,
            out_channels=embed_channels,
            depth=body_depth,
            hidden_channels=body_channels,
            n_blocks=body_n_blocks,
            kernel_size=body_kernel_size,
            pre_norm=False,
            activation=activation,
            dtype=dtype,
        )

        self.out_tanh = out_tanh
        self.equivariant = equivariant

    def __call__(self, state, nn_state):
        x = state.observation
        out = self.forward(x, nn_state)
        return out

    def forward(self, x, nn_state):
        if not self.equivariant:
            x1 = x.transpose(2, 0, 1)

            out = self.body(x1)
            out = jnp.ravel(out)

            v = self.value_head(out).astype(jnp.float32)
            p = self.policy_head(out).astype(jnp.float32)
            if self.out_tanh:
                v = jnp.tanh(v)

            return (p, jnp.squeeze(v)), nn_state

        raise NotImplementedError
        # D4 equivariance
        x_flipped = jnp.flip(x, axis=0)
        boards = jnp.stack(
            [jnp.rot90(x, k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(x_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        )  # (8, 8, 8, C)
        boards = boards.transpose((0, 3, 1, 2))
        outs = jax.lax.map(self.body, boards)
        outs = outs.reshape(8, -1)  # (8, 8*8*embed_channels)
        vs = jax.vmap(self.value_head)(outs).squeeze()

        if self.out_tanh:
            vs = jnp.tanh(vs)

        vs = jnp.mean(vs)

        ps = self.policy_head(outs[0])  # (8, n_actions)

        return ps.astype(jnp.float32), vs.astype(jnp.float32)
