"""Loading already-translated MiniZero Equinox checkpoints."""

import json
from typing import NamedTuple

import equinox as eqx
import jax

from avi.paths import CONFIG_ROOT, resolve_repo_path


class MiniZeroSpec(NamedTuple):
    environment_name: str
    network_game_name: str
    num_input_channels: int
    input_channel_height: int
    input_channel_width: int
    num_hidden_channels: int
    hidden_channel_height: int
    hidden_channel_width: int
    num_blocks: int
    action_size: int
    num_value_hidden_channels: int
    discrete_value_size: int

    def network_kwargs(self):
        values = self._asdict()
        values["game_name"] = values.pop("network_game_name")
        values.pop("environment_name")
        return values


def get_spec(game_name):
    config_path = CONFIG_ROOT / "minizero" / f"{game_name}.json"
    with config_path.open() as config_file:
        values = json.load(config_file)
    values["environment_name"] = game_name
    try:
        return MiniZeroSpec(**values)
    except TypeError as error:
        raise ValueError(f"Invalid MiniZero configuration for {game_name}") from error


def create_network(game_name, key=None, precision="bfloat16"):
    key = jax.random.PRNGKey(0) if key is None else key
    from avi.minizero.networks.go import AlphaZeroNetwork as GoNetwork
    from avi.minizero.networks.othello import AlphaZeroNetwork as OthelloNetwork

    spec = get_spec(game_name)
    network = GoNetwork if spec.environment_name == "go9x9" else OthelloNetwork
    if precision not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported MiniZero precision: {precision}")
    return eqx.nn.make_with_state(network)(**spec.network_kwargs(), key=key, precision=precision)


def load_checkpoint(path, game_name, precision="bfloat16"):
    """Load a checkpoint produced by ``train.py`` for a MiniZero network."""
    template = create_network(game_name, precision=precision)
    checkpoint_path = resolve_repo_path(path)
    checkpoint = eqx.tree_deserialise_leaves(checkpoint_path, {"net": template[0], "state": template[1]})
    return eqx.nn.inference_mode(checkpoint["net"]), checkpoint["state"]


__all__ = ["MiniZeroSpec", "create_network", "get_spec", "load_checkpoint"]
