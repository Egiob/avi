from functools import partial
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import pgx.core as core
from pgx._src.struct import dataclass
from pgx._src.types import Array, PRNGKey

FALSE = jnp.bool_(False)
TRUE = jnp.bool_(True)


class GameState(NamedTuple):
    # 0(black), 1(white)
    step_count: Array
    board: Array  # <0(oppo), 0(empty), 0<(self)
    terminated: Array

    @property
    def color(self) -> Array:
        return self.step_count % 2


class Game:
    def __init__(self, size: int, allow_swap: bool):
        self.size = size
        self.allow_swap = allow_swap

    def init(self) -> GameState:
        return GameState(
            step_count=jnp.int32(0),
            board=jnp.zeros(self.size * self.size, jnp.int32),
            terminated=FALSE,
        )

    def step(self, state: GameState, action: Array) -> GameState:
        if self.allow_swap:
            return jax.lax.cond(
                action != self.size * self.size,
                lambda: partial(_step, size=self.size)(state, action),
                lambda: partial(_swap, size=self.size)(state),
            )

        return _step(state, action, size=self.size)

    def observe(self, state: GameState, color: Optional[Array] = None) -> Array:
        return _observe(state, color, self.size)

    def legal_action_mask(self, state: GameState) -> Array:
        if self.allow_swap:
            return jnp.append(state.board == 0, state.step_count == 1)
        return jnp.append(state.board == 0, FALSE)

    def is_terminal(self, state: GameState) -> Array:
        return state.terminated

    def rewards(self, state: GameState) -> Array:
        return jax.lax.select(
            state.terminated,
            jnp.float32([1, 1]).at[state.color].set(-1),
            jnp.zeros(2, jnp.float32),
        )


def _is_terminal(state: GameState, action: Array, size: int) -> Array:
    top, bottom = jax.lax.cond(
        state.color == 0,
        lambda: (state.board[::size], state.board[size - 1 :: size]),
        lambda: (state.board[:size], state.board[-size:]),
    )
    target_id = state.board[action]  # target_id != 0
    return (top == target_id).any() & (bottom == target_id).any()


def _step(state: GameState, action: Array, size: int) -> GameState:
    set_place_id = action + 1
    board = state.board.at[action].set(set_place_id)
    neighbour = _neighbour(action, size)

    def merge(i, b):
        adj_pos = neighbour[i]
        return jax.lax.cond(
            (adj_pos >= 0) & (b[adj_pos] > 0),
            lambda: jnp.where(b == b[adj_pos], set_place_id, b),
            lambda: b,
        )

    board = jax.lax.fori_loop(0, 6, merge, board)

    state = state._replace(
        step_count=state.step_count + 1,
        board=board * -1,
    )
    return state._replace(terminated=_is_terminal(state, action, size))


def _swap(state: GameState, size: int) -> GameState:
    ix = jnp.nonzero(state.board, size=1)[0]
    row = ix // size
    col = ix % size
    swapped_ix = col * size + row
    set_place_id = swapped_ix + 1
    board = state.board.at[ix].set(0).at[swapped_ix].set(set_place_id)
    return state._replace(
        step_count=state.step_count + 1,
        board=board * -1,
    )


def _observe(state: GameState, color: Optional[Array], size: int) -> Array:
    if color is None:
        color = state.color

    board = state.board.reshape((size, size))
    board = jax.lax.select(color == state.color, board, -board)
    board = jnp.where(state.color == 0, board, board.T)
    my_board = board * 1 > 0
    opp_board = board * -1 > 0
    ones = jnp.ones_like(my_board)
    color = color * ones
    can_swap = (state.step_count == 1) * ones

    return jnp.stack([my_board, opp_board, color, can_swap], 2, dtype=jnp.bool_)


def _neighbour(xy, size):
    """
        (x,y-1)   (x+1,y-1)
    (x-1,y)    (x,y)    (x+1,y)
       (x-1,y+1)   (x,y+1)
    """
    x = xy // size
    y = xy % size
    xs = jnp.array([x, x + 1, x - 1, x + 1, x - 1, x])
    ys = jnp.array([y - 1, y - 1, y, y, y + 1, y + 1])
    on_board = (0 <= xs) & (xs < size) & (0 <= ys) & (ys < size)
    return jnp.where(on_board, xs * size + ys, -1)


@dataclass
class State(core.State):
    current_player: Array
    observation: Array
    rewards: Array
    terminated: Array
    truncated: Array
    legal_action_mask: Array
    step_count: Array
    _step_count: Array
    _player_order: Array  # [0, 1] or [1, 0]
    _x: GameState

    @property
    def env_id(self) -> core.EnvId:
        return "hex"


class _Hex(core.Env):
    def __init__(self, *, size: int = 11, allow_swap: bool = False):
        super().__init__()
        assert isinstance(size, int)
        self.size = size
        self._game = Game(size=size, allow_swap=allow_swap)

    def _init(self, key: PRNGKey) -> State:
        _player_order = jnp.array([0, 1], dtype=jnp.int32)
        x = self._game.init()
        return State(
            current_player=_player_order[x.color],
            observation=jnp.zeros((self.size, self.size, 4), dtype=jnp.bool_),
            rewards=jnp.zeros(2, dtype=jnp.float32),
            terminated=FALSE,
            truncated=FALSE,
            legal_action_mask=jnp.ones(self.size * self.size + 1, dtype=jnp.bool_).at[-1].set(FALSE),
            step_count=jnp.int32(0),
            _step_count=jnp.int32(0),
            _player_order=_player_order,
            _x=x,
        )

    def _step(self, state: core.State, action: Array, key) -> State:
        del key
        assert isinstance(state, State)
        x = self._game.step(state._x, action)
        return state.replace(  # type:ignore
            current_player=state._player_order[x.color],
            legal_action_mask=self._game.legal_action_mask(x),
            terminated=self._game.is_terminal(x),
            rewards=self._game.rewards(x)[state._player_order],
            _x=x,
            step_count=state._step_count + 1,
        )

    def _observe(self, state: core.State, player_id: Array) -> Array:
        assert isinstance(state, State)
        color = jax.lax.select(player_id == state.current_player, state._x.color, 1 - state._x.color)
        return self._game.observe(state._x, color)

    @property
    def id(self) -> core.EnvId:
        return "hex"

    @property
    def version(self) -> str:
        return "v0"

    @property
    def num_players(self) -> int:
        return 2


class Hex:
    def __init__(self, *, gamma: float = 1.0, size: int = 11, allow_swap: bool = False):
        self._env = _Hex(size=size, allow_swap=allow_swap)
        self._gamma = gamma
        self.max_depth = size**2 + 1

    def init(self):
        return self._env.init(jax.random.PRNGKey(0))

    def step(self, state: core.State, action: Array):
        return self._env.step(state, action)

    @property
    def size(self) -> int:
        return self._env.size

    @property
    def n_actions(self) -> int:
        return self._env.num_actions

    @property
    def gamma(self):
        return self._gamma

    def sample_sym(self, obs, lam, probs, random_key):
        size = self.size
        x = obs
        x_flipped = jnp.flip(x, axis=(0, 1))
        all_obs = jnp.stack([x, x_flipped])  # (2, size, size, C)

        lam_spatial = lam[: size**2].reshape(size, size)
        lam_flipped = jnp.flip(lam_spatial, axis=(0, 1))
        lam_boards = jnp.stack([lam_spatial, lam_flipped]).reshape(2, size**2)  # (2, size**2)
        all_lams = jnp.concatenate([lam_boards, lam[size**2 :][None].repeat(2, axis=0)], axis=-1)

        probs_spatial = probs[: size**2].reshape(size, size)
        probs_flipped = jnp.flip(probs_spatial, axis=(0, 1))
        probs_boards = jnp.stack([probs_spatial, probs_flipped]).reshape(2, size**2)  # (2, 64)
        all_probs = jnp.concatenate([probs_boards, probs[size**2 :][None].repeat(2, axis=0)], axis=-1)

        idx = jax.random.randint(random_key, (), 0, 2)

        new_obs = all_obs[idx]
        new_lam = all_lams[idx]
        new_probs = all_probs[idx]

        return new_obs, new_lam, new_probs
