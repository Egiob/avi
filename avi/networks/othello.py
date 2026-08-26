import equinox as eqx
import jax
import jax.numpy as jnp

from avi.networks.backbones import ConvResNet, DenseResNet
from avi.networks.layers import MixedPrecisionMLP


class AZNetDense(eqx.Module):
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
        equivariant=False,
        out_tanh=False,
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

        self.equivariant = equivariant
        self.out_tanh = out_tanh

    def __call__(self, state, nn_state):
        x = state.observation
        out = self.forward(x, nn_state)
        return out

    def forward(self, x, nn_state):
        if not self.equivariant:
            x1 = jnp.ravel(x[..., :2])
            x1 = jnp.concatenate([x1, x[0, 0, 2:]])
            out = self.body(x1)
            v = self.value_head(out).squeeze(-1)
            p = self.policy_head(out)

            if self.out_tanh:
                v = jnp.tanh(v)

            return (p, jnp.squeeze(v)), nn_state

        raise NotImplementedError

        # D4 equivariance

        x_flipped = jnp.flip(x[..., :2], axis=0)
        boards = jnp.stack(
            [jnp.rot90(x[..., :2], k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(x_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        )  # (8, 8, 8, C)
        boards = boards.reshape((8, -1))  # (8, 8*8*C)
        boards = jnp.concatenate([boards, x[:8, 0, 2:]], axis=-1)

        outs = jax.vmap(self.body)(boards)  # (8, embed_dim)
        v = jax.vmap(self.value_head)(outs).mean()

        p = self.policy_head(outs[0])

        if self.out_tanh:
            v = jnp.tanh(v)
        # ps = jax.vmap(self.policy_head)(outs)  # (8, n_actions)
        # vs = jnp.mean(vs)

        # # unrotate/unflip policy outputs (64 actions + 1 pass)
        # ps_boards = ps[:, :-1].reshape((8, x.shape[0], x.shape[1]))  # (8, 8, 8)

        # # First 4: simple un-rotation
        # ps_boards_rot = [jnp.rot90(ps_boards[i], k=-i, axes=(0, 1)) for i in range(4)]

        # # Next 4: un-rotation then un-flip (inverse of Fold -> Rotate is Rotate^-1 -> Fold)
        # ps_boards_flip = [
        #     jnp.flip(jnp.rot90(ps_boards[4 + i], k=-i, axes=(0, 1)), axis=0)
        #     for i in range(4)
        # ]

        # ps_boards = jnp.stack(ps_boards_rot + ps_boards_flip, axis=0)
        # ps_boards = jnp.mean(ps_boards, axis=0)  # (8, 8)
        # ps_rest = ps[:, -1:]  # (8, 1)
        # ps_rest = jnp.mean(ps_rest, axis=0)  # (1,)
        # ps = jnp.concatenate([ps_boards.ravel(), ps_rest], axis=0)  # (64 + 1,)

        return p.astype(jnp.float32), v.astype(jnp.float32)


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
        # x_flipped = jnp.flip(x, axis=0)
        # boards = jnp.stack(
        #     [jnp.rot90(x, k=i, axes=(0, 1)) for i in range(4)]
        #     + [jnp.rot90(x_flipped, k=i, axes=(0, 1)) for i in range(4)],
        #     axis=0,
        # )  # (8, 8, 8, C)
        # boards = boards.transpose((0, 3, 1, 2))
        # outs = jax.lax.map(self.body, boards)
        # outs = outs.reshape(8, -1)  # (8, 8*8*embed_channels)
        # vs = jax.vmap(self.value_head)(outs).squeeze()

        # if self.out_tanh:
        #     vs = jnp.tanh(vs)

        # vs = jnp.mean(vs)

        # ps = self.policy_head(outs[0])  # (8, n_actions)

        # # unrotate/unflip policy outputs (64 actions + 1 pass)
        # ps_boards = ps[:, :-1].reshape((8, x.shape[0], x.shape[1]))  # (8, 8, 8)

        # # First 4: simple un-rotation
        # ps_boards_rot = [jnp.rot90(ps_boards[i], k=-i, axes=(0, 1)) for i in range(4)]

        # # Next 4: un-rotation then un-flip (inverse of Fold -> Rotate is Rotate^-1 -> Fold)
        # ps_boards_flip = [
        #     jnp.flip(jnp.rot90(ps_boards[4 + i], k=-i, axes=(0, 1)), axis=0)
        #     for i in range(4)
        # ]

        # ps_boards = jnp.stack(ps_boards_rot + ps_boards_flip, axis=0)
        # ps_boards = jnp.mean(ps_boards, axis=0)  # (8, 8)
        # ps_rest = ps[:, -1:]  # (8, 1)
        # ps_rest = jnp.mean(ps_rest, axis=0)  # (1,)
        # ps = jnp.concatenate([ps_boards.ravel(), ps_rest], axis=0)  # (64 + 1,)

        # return ps.astype(jnp.float32), vs.astype(jnp.float32)
