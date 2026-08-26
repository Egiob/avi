import equinox as eqx
import jax
import jax.numpy as jnp

from avi.networks.backbones import ConvResNet, DenseResNet
from avi.networks.layers import MixedPrecisionMLP


class AZNet(eqx.Module):
    body: eqx.nn.MLP
    value_head: eqx.nn.MLP
    policy_head: eqx.nn.MLP
    equivariant: bool
    out_tanh: bool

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
        equivariant,
        out_tanh,
        dtype=jnp.float32,
    ):
        if dtype == jnp.bfloat16:
            MLP = MixedPrecisionMLP
        else:
            MLP = eqx.nn.MLP
        random_key, subkey = jax.random.split(key)
        self.value_head = MLP(
            key=subkey,
            in_size=embed_dim,
            out_size=1,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=jnp.float32,
        )
        random_key, subkey = jax.random.split(random_key)
        self.policy_head = MLP(
            key=subkey,
            in_size=embed_dim,
            out_size=n_actions,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=jnp.float32,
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

        self.equivariant = equivariant
        self.out_tanh = out_tanh

    def __call__(self, state, nn_state):
        x = state.observation
        out = self.forward(x, nn_state)
        return out

    def forward(self, x, nn_state):
        color = x[0, 0, 2][None]
        x1 = x[..., :2]
        x2 = jnp.flip(x1, axis=(0, 1))

        x1 = x1.ravel()
        x2 = x2.ravel()

        o1 = self.body(x1)
        v1 = jnp.squeeze(self.value_head(o1))
        if self.equivariant:
            o2 = self.body(x2)
            v2 = jnp.squeeze(self.value_head(o2))
            v = (v1 + v2) / 2
        else:
            v = v1

        p1 = self.policy_head(o1)[:-1]
        p1_logits_board = p1.reshape(x.shape[0], x.shape[1])

        if self.equivariant:
            p2 = self.policy_head(o2)[:-1]
            p2_logits_board = p2.reshape(x.shape[0], x.shape[1])

            p2_logits_board = jnp.flip(p2_logits_board, axis=(0, 1))
            p_logits_board = (p1_logits_board + p2_logits_board) / 2

        else:
            p_logits_board = p1_logits_board

        p = jnp.where(color == 0, p_logits_board, p_logits_board.T)
        p = p.ravel()

        if self.out_tanh:
            v = jnp.tanh(v)
        return (jnp.concatenate([p, jnp.array([-1e9])]), v), nn_state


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
        pre_norm=False,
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
            dtype=dtype,
        )
        random_key, subkey = jax.random.split(random_key)
        self.policy_head = MLP(
            key=subkey,
            in_size=in_dims[0] * in_dims[1] * embed_channels,
            out_size=n_actions,
            depth=head_depth,
            width_size=head_width,
            activation=activation,
            dtype=dtype,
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
            activation=activation,
            pre_norm=pre_norm,
            dtype=dtype,
        )

        self.out_tanh = out_tanh
        self.equivariant = equivariant

    def __call__(self, state, nn_state):
        x = state.observation
        out = self.forward(x, nn_state)
        return out

    def forward(self, x, nn_state):
        color = x[0, 0, 2][None]
        x1 = x
        x2 = jnp.flip(x1, axis=(0, 1))

        x1 = x1.transpose(2, 0, 1)
        x2 = x2.transpose(2, 0, 1)

        o1 = jnp.ravel(self.body(x1))
        o2 = jnp.ravel(self.body(x2))

        v1 = jnp.squeeze(self.value_head(o1))
        v2 = jnp.squeeze(self.value_head(o2))

        if self.out_tanh:
            v1 = jnp.tanh(v1)
            v2 = jnp.tanh(v2)

        v = (v1 + v2) / 2

        p1 = self.policy_head(o1)[:-1]
        p1_logits_board = p1.reshape(x.shape[0], x.shape[1])

        if self.equivariant:
            p2 = self.policy_head(o2)[:-1]
            p2_logits_board = p2.reshape(x.shape[0], x.shape[1])

            p2_logits_board = jnp.flip(p2_logits_board, axis=(0, 1))
            p_logits_board = (p1_logits_board + p2_logits_board) / 2

        else:
            p_logits_board = p1_logits_board
            v = v1

        p = jnp.where(color == 0, p_logits_board, p_logits_board.T)
        p = p.ravel()

        return (jnp.concatenate([p, jnp.array([-1e9])]), v), nn_state
