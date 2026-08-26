import equinox as eqx
import jax
import jax.numpy as jnp

from avi.utils import get_activation


def create_network(p, seed):
    env_name = p["env"]["name"]

    if env_name == "go9x9":
        from avi.networks.go import AZNetConv, AZNetDense

        if p["net"]["arch"].lower() == "dense":
            net, state = eqx.nn.make_with_state(AZNetDense)(
                jax.random.PRNGKey(seed),
                in_size=9 * 9 * 18,
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                body_depth=p["net"]["body"]["depth"],
                body_width=p["net"]["body"]["width"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                embed_dim=p["net"]["embed_dim"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                out_tanh=p["net"]["out_tanh"],
                equivariant=p["net"]["equivariant"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )

        elif p["net"]["arch"].lower() == "conv":
            net, state = eqx.nn.make_with_state(AZNetConv)(
                jax.random.PRNGKey(seed),
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                in_dims=(9, 9),
                in_channels=18,
                body_channels=p["net"]["body"]["channels"],
                embed_channels=p["net"]["embed_channels"],
                body_depth=p["net"]["body"]["depth"],
                body_kernel_size=p["net"]["body"]["kernel_size"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                out_tanh=p["net"]["out_tanh"],
                equivariant=p["net"]["equivariant"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )

        elif p["net"]["arch"].lower() == "minizero":
            from avi.minizero.checkpoint import create_network as create_minizero_network

            net, state = create_minizero_network(env_name, key=jax.random.PRNGKey(seed))

        elif p["net"]["arch"].lower() == "minizero_pretrain":
            from avi.minizero.checkpoint import create_network as create_minizero_network
            from avi.minizero.torchax.translate import load_pt_to_equinox
            from avi.paths import resolve_repo_path

            net, state = create_minizero_network(env_name, key=jax.random.PRNGKey(seed))
            torch_checkpoint = p["net"].get("torch_checkpoint")
            if not torch_checkpoint:
                raise ValueError("MiniZero pretraining requires net.torch_checkpoint")
            net, state = load_pt_to_equinox(resolve_repo_path(torch_checkpoint), net, state)

    elif env_name == "c4":
        from avi.networks.c4 import AZNetConv, AZNetDense

        if p["net"]["arch"].lower() == "dense":
            net, state = eqx.nn.make_with_state(AZNetDense)(
                jax.random.PRNGKey(seed),
                in_size=6 * 7 * 2,
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                body_depth=p["net"]["body"]["depth"],
                body_width=p["net"]["body"]["width"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                embed_dim=p["net"]["embed_dim"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                out_tanh=p["net"]["out_tanh"],
                equivariant=p["net"]["equivariant"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )
        elif p["net"]["arch"].lower() == "conv":
            net, state = eqx.nn.make_with_state(AZNetConv)(
                jax.random.PRNGKey(seed),
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                in_dims=(6, 7),
                in_channels=2,
                body_channels=p["net"]["body"]["channels"],
                embed_channels=p["net"]["embed_channels"],
                body_depth=p["net"]["body"]["depth"],
                body_kernel_size=p["net"]["body"]["kernel_size"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                out_tanh=p["net"]["out_tanh"],
                equivariant=p["net"]["equivariant"],
                pre_norm=p["net"]["pre_norm"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )
        else:
            raise ValueError(f"Unknown architecture: {p['net']['arch']}")

    elif env_name == "hex":
        from avi.networks.hex import AZNet, AZNetConv

        if p["net"]["arch"].lower() == "dense":
            net, state = eqx.nn.make_with_state(AZNet)(
                jax.random.PRNGKey(seed),
                in_size=p["env"]["size"] ** 2 * 2,
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                body_depth=p["net"]["body"]["depth"],
                body_width=p["net"]["body"]["width"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                embed_dim=p["net"]["embed_dim"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                equivariant=p["net"]["equivariant"],
                out_tanh=p["net"]["out_tanh"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )
        elif p["net"]["arch"].lower() == "conv":
            net, state = eqx.nn.make_with_state(AZNetConv)(
                jax.random.PRNGKey(seed),
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                in_dims=(7, 7),
                in_channels=4,
                body_channels=p["net"]["body"]["channels"],
                embed_channels=p["net"]["embed_channels"],
                body_depth=p["net"]["body"]["depth"],
                body_kernel_size=p["net"]["body"]["kernel_size"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                out_tanh=p["net"]["out_tanh"],
                equivariant=p["net"]["equivariant"],
                pre_norm=p["net"]["pre_norm"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )

    elif env_name == "othello":
        from avi.networks.othello import AZNetConv, AZNetDense

        if p["net"]["arch"].lower() == "dense":
            net, state = eqx.nn.make_with_state(AZNetDense)(
                jax.random.PRNGKey(seed),
                in_size=8 * 8 * 2 + 2,
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                body_depth=p["net"]["body"]["depth"],
                body_width=p["net"]["body"]["width"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                embed_dim=p["net"]["embed_dim"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                equivariant=p["net"]["equivariant"],
                out_tanh=p["net"]["out_tanh"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )

        elif p["net"]["arch"].lower() == "conv":
            net, state = eqx.nn.make_with_state(AZNetConv)(
                jax.random.PRNGKey(seed),
                head_depth=p["net"]["head"]["depth"],
                head_width=p["net"]["head"]["width"],
                in_dims=(8, 8),
                in_channels=4,
                body_channels=p["net"]["body"]["channels"],
                embed_channels=p["net"]["embed_channels"],
                body_depth=p["net"]["body"]["depth"],
                body_kernel_size=p["net"]["body"]["kernel_size"],
                body_n_blocks=p["net"]["body"]["n_blocks"],
                activation=get_activation(p["net"]["activation"]),
                n_actions=p["env"]["n_actions"],
                out_tanh=p["net"]["out_tanh"],
                equivariant=p["net"]["equivariant"],
                pre_norm=p["net"]["pre_norm"],
                dtype=jnp.dtype(p["net"]["dtype"]),
            )

        elif p["net"]["arch"].lower() == "minizero":
            from avi.minizero.checkpoint import create_network as create_minizero_network

            net, state = create_minizero_network(env_name, key=jax.random.PRNGKey(seed))

        elif p["net"]["arch"].lower() == "minizero_pretrain":
            from avi.minizero.checkpoint import create_network as create_minizero_network
            from avi.minizero.torchax.translate import load_pt_to_equinox
            from avi.paths import resolve_repo_path

            net, state = create_minizero_network(env_name, key=jax.random.PRNGKey(seed))
            torch_checkpoint = p["net"].get("torch_checkpoint")
            if not torch_checkpoint:
                raise ValueError("MiniZero pretraining requires net.torch_checkpoint")
            net, state = load_pt_to_equinox(resolve_repo_path(torch_checkpoint), net, state)
        else:
            raise ValueError(f"Unknown architecture: {p['net']['arch']}")
    else:
        raise ValueError(f"Unknown env_name: {env_name}")

    return net, state


__all__ = ["create_network"]
