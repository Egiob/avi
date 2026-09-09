"""Loaders for pre-solved evaluation datasets."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from avi.paths import DATA_ROOT
from avi.utils import play_moves


def _data_path(relative_path):
    """Resolve a benchmark path relative to this repository."""
    return DATA_ROOT / relative_path


def load_c4_prediction_datasets(env):
    datasets = {}
    for name in ("random", "greedy"):
        dataframe = pd.read_parquet(_data_path(f"c4/{name}.parquet"))
        states = [play_moves(np.fromiter(sequence, dtype=int), env) for sequence in dataframe.seq]
        states = jax.tree.map(lambda *items: jnp.stack(items), *states)
        datasets[name] = {
            "states": states,
            "sequences": dataframe.seq.values,
            "values": np.sign(dataframe.value.values),
            "q_values": np.sign(np.stack(dataframe.q_values.values)),
        }
    return datasets


def load_hex_prediction_dataset(env):
    dataframe = pd.read_parquet(_data_path("hex/random.parquet"))
    sequences = dataframe["sequence"].fillna("").map(lambda value: value.split(",") if value else [])
    states = []
    for sequence in sequences:
        moves = np.asarray(sequence, dtype=np.int32) + np.int32(1)
        states.append(play_moves(moves, env))
    states = jax.tree.map(lambda *items: jnp.stack(items), *states)
    return {
        "states": states,
        "sequences": dataframe["sequence"].values,
        "values": np.sign(dataframe["value"].to_numpy()),
        "q_values": np.sign(np.stack(dataframe["q_values"].to_numpy())),
    }


class SolvedDatasetEvaluator:
    def __init__(self, datasets, vmap_policy):
        self.vmap_policy = vmap_policy
        self.datasets = datasets
        self.vmap_value = eqx.filter_jit(
            lambda net, states, net_state: jax.vmap(net, in_axes=(0, None))(states, net_state)
        )

    def evaluate(self, random_key, net, net_state):
        results = {}
        for name, dataset in self.datasets.items():
            states = dataset["states"]
            n_states = len(dataset["sequences"])
            random_key, *subkeys = jax.random.split(random_key, n_states + 1)
            actions = self.vmap_policy(net, net_state, states, jnp.asarray(subkeys))
            (_, predictions), _ = self.vmap_value(net, states, net_state)
            actions = np.asarray(actions)
            predictions = np.asarray(predictions)
            values = dataset["values"]
            q_values = dataset["q_values"]
            regrets = values - q_values[np.arange(n_states), actions]
            results[name] = {
                "mae": np.abs(values - predictions).mean(),
                "mse": np.square(values - predictions).mean(),
                "regret": regrets.mean(),
                "df": pd.DataFrame(
                    {
                        "seq": dataset["sequences"],
                        "value": values,
                        "pred_value": predictions,
                        "action": actions,
                        "q_value": q_values[np.arange(n_states), actions],
                    }
                ),
            }
        return results


__all__ = [
    "SolvedDatasetEvaluator",
    "load_c4_prediction_datasets",
    "load_hex_prediction_dataset",
]
