"""Shared evaluation of agents from solved opening positions."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from avi.evaluation.datasets import _data_path
from avi.evaluation.oracle import play_oracle_game
from avi.utils import play_moves, take


def generate_go_openings(env):
    """Generate deterministic Go positions after one legal non-pass move."""
    step = jax.jit(env.step)
    initial_state = env.init()
    states = []
    for action in np.where(initial_state.legal_action_mask)[0]:
        if action == env._env._game.size**2:
            continue
        states.append(step(initial_state, jnp.asarray(action, dtype=jnp.int32)))
    return jax.tree.map(lambda *items: jnp.stack(items), *states)


def generate_othello_openings(env):
    """Generate the 54 unique Othello positions reachable after three plies."""
    step = jax.jit(env.step)
    current_layer = [env.init()]
    for _ in range(3):
        next_layer = []
        for state in current_layer:
            if state.terminated:
                continue
            for action in np.where(state.legal_action_mask)[0]:
                next_layer.append(step(state, jnp.asarray(action, dtype=jnp.int32)))
        unique_states = {}
        for state in next_layer:
            observation_key = np.asarray(state.observation).tobytes()
            unique_states.setdefault(observation_key, state)
        current_layer = list(unique_states.values())
    return jax.tree.map(lambda *items: jnp.stack(items), *current_layer)


def load_c4_openings(env):
    dataframe = pd.read_parquet(_data_path("c4/openings.parquet"))
    states = [play_moves(np.fromiter(sequence, dtype=int), env) for sequence in dataframe.seq]
    states = jax.tree.map(lambda *items: jnp.stack(items), *states)
    return states, dataframe.seq.values, np.sign(dataframe.value.values)


def load_hex_openings(env):
    dataframe = pd.read_parquet(_data_path("hex/openings.parquet"))
    # The file contains every opening and its 180-degree rotation. Retain the
    # lexicographically canonical representative of each pair.
    canonical = []
    for sequence in dataframe.seq:
        sequence = np.asarray(sequence, dtype=np.int32)
        rotated = 48 - sequence
        canonical.append(tuple(sequence.tolist()) <= tuple(rotated.tolist()))
    dataframe = dataframe.loc[canonical].reset_index(drop=True)

    states = []
    for sequence in dataframe.seq:
        moves = np.asarray(sequence, dtype=np.int32) + np.int32(1)
        states.append(play_moves(moves, env))
    states = jax.tree.map(lambda *items: jax.numpy.stack(items), *states)
    return states, dataframe.seq.values, np.sign(dataframe.value.values)


class OracleOpeningEvaluator:
    """Play both sides of a solved opening benchmark against an oracle."""

    def __init__(self, env, vmap_step, vmap_policy, oracle, loader, metadata_update=None):
        self.vmap_step = vmap_step
        self.vmap_policy = vmap_policy
        self.oracle = oracle
        self.metadata_update = metadata_update
        self.states, self.sequences, self.values = loader(env)

    def evaluate(self, random_key, net, net_state):
        frames = []
        for oracle_plays_first, mask in ((False, self.values > -1), (True, self.values < 1)):
            indices = np.nonzero(mask)[0]
            rewards = play_oracle_game(
                random_key,
                take(self.states, indices),
                self.sequences[indices],
                self.vmap_step,
                self.vmap_policy,
                net,
                net_state,
                self.oracle.action,
                oracle_plays_first=oracle_plays_first,
                update_metadata_fn=self.metadata_update,
            )
            values = self.values[indices]
            if oracle_plays_first:
                values = -values
                rewards = -rewards
            frame = pd.DataFrame(
                {
                    "seq": self.sequences[indices],
                    "opening_value": values,
                    "reward": rewards,
                    "first_player": "oracle" if oracle_plays_first else "agent",
                }
            )
            frames.append(frame)

        return pd.concat(frames, ignore_index=True)


__all__ = [
    "OracleOpeningEvaluator",
    "generate_go_openings",
    "generate_othello_openings",
    "load_c4_openings",
    "load_hex_openings",
]
