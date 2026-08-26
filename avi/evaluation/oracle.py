"""Shared oracle-game execution and solver adapters."""

import jax
import numpy as np

from avi.utils import take


def play_oracle_game(
    random_key,
    init_states,
    metadata,
    vmap_step_fn,
    vmap_policy_fn,
    net,
    net_state,
    oracle_action_fn,
    oracle_plays_first,
    update_metadata_fn=None,
):
    """Play batched agent-vs-oracle games from arbitrary opening states.

    ``oracle_action_fn`` receives ``(state, metadata, random_key)``. Metadata
    is useful for solvers such as C4 that operate on move sequences rather
    than environment states.
    """
    batch_size = init_states.terminated.shape[0]
    states = init_states
    metadata = list(metadata) if metadata is not None else [None] * batch_size
    rewards = np.zeros(batch_size, dtype=np.float32)
    dones = np.zeros(batch_size, dtype=bool)
    root_players = states.current_player
    oracle_turn = oracle_plays_first

    while not dones.all():
        if oracle_turn:
            random_key, *keys = jax.random.split(random_key, batch_size + 1)
            actions = [
                oracle_action_fn(take(states, i), metadata[i], key) if not dones[i] else 0 for i, key in enumerate(keys)
            ]
            for i, action in enumerate(actions):
                if action == -1 and not dones[i]:
                    rewards[i] = 1 if oracle_plays_first else -1
                    dones[i] = True
            states = vmap_step_fn(states, jax.numpy.asarray(actions))
            if update_metadata_fn is not None:
                metadata = update_metadata_fn(metadata, actions)
            rewards += np.asarray(states.rewards[jax.numpy.arange(batch_size), root_players] * (1 - dones))
            dones = dones | np.asarray(states.terminated)
        else:
            random_key, *keys = jax.random.split(random_key, batch_size + 1)
            actions = vmap_policy_fn(net, net_state, states, jax.numpy.asarray(keys))
            states = vmap_step_fn(states, jax.numpy.asarray(actions))
            if update_metadata_fn is not None:
                metadata = update_metadata_fn(metadata, actions)
            rewards += np.asarray(states.rewards[jax.numpy.arange(batch_size), root_players] * (1 - dones))
            dones = dones | np.asarray(states.terminated)
        oracle_turn = not oracle_turn

    return rewards


class C4Oracle:
    def __init__(self):
        try:
            import c4_solver
        except ImportError:
            self._solver = None
            return
        self._c4_solver = c4_solver
        self._solver = c4_solver.Solver()

    @property
    def available(self):
        return self._solver is not None

    def action(self, state, sequence, random_key=None):
        values = self._solver.solve_children(self._c4_solver.Position.from_seq(sequence))
        action = np.argmax(values)
        return -1 if values[action] > 0 else action


class HexOracle:
    def __init__(self):
        try:
            import hex_solver
        except ImportError:
            self._solver = None
            return
        self._hex_solver = hex_solver
        self._solver = hex_solver

    @property
    def available(self):
        return self._solver is not None

    def action(self, state, metadata=None, random_key=None):
        board = state.observation[..., 0] + 2 * state.observation[..., 1]
        root_value = self._solver.solve(board)
        if root_value == -1:
            legal_actions = np.nonzero(np.asarray(state.legal_action_mask))[0]
            return int(jax.random.choice(random_key, legal_actions))
        return -1


__all__ = ["C4Oracle", "HexOracle", "play_oracle_game"]
