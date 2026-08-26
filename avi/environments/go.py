from typing import NamedTuple, Optional

import jax
import pgx.core as core
from jax import Array, lax
from jax import numpy as jnp
from pgx._src.struct import dataclass
from pgx._src.types import PRNGKey

ZOBRIST_BOARD = jax.random.randint(jax.random.PRNGKey(12345), (3, 19 * 19, 2), 0, 2**31 - 1, jnp.uint32)


class GameState(NamedTuple):
    step_count: Array = jnp.int32(0)
    # ids of representative stone (smallest) in the connected stones
    board: Array = jnp.zeros(19 * 19, dtype=jnp.int32)  # b > 0, w < 0, empty = 0
    board_history: Array = jnp.full((8, 19 * 19), 2, dtype=jnp.int32)  # for obs
    num_captured: Array = jnp.zeros(2, dtype=jnp.int32)  # (b, w)
    consecutive_pass_count: Array = jnp.int32(0)
    ko: Array = jnp.int32(-1)  # by SSK
    is_psk: Array = jnp.bool_(False)
    hash_history: Array = jnp.zeros((19 * 19 * 2, 2), dtype=jnp.uint32)

    @property
    def color(self) -> Array:
        return self.step_count % 2


class Game:
    def __init__(
        self,
        size: int = 19,
        komi: float = 7.5,
        history_length: int = 8,
        max_termination_steps: Optional[int] = None,
    ):
        self.size = size
        self.komi = komi
        self.history_length = history_length
        self.max_termination_steps = size * size * 2 if max_termination_steps is None else max_termination_steps

    def init(self) -> GameState:
        return GameState(
            board=jnp.zeros(self.size**2, dtype=jnp.int32),
            board_history=jnp.full((self.history_length, self.size**2), 2, dtype=jnp.int32),
            hash_history=jnp.zeros((self.max_termination_steps, 2), dtype=jnp.uint32),
        )

    def step(self, state: GameState, action: Array) -> GameState:
        state = state._replace(ko=jnp.int32(-1))
        # update state
        state = lax.cond(
            (action < self.size * self.size),
            lambda: _apply_action(state, action, self.size),
            lambda: _apply_pass(state),
        )
        # update board history
        board_history = jnp.roll(state.board_history, self.size**2)
        board_history = board_history.at[0].set(jnp.clip(state.board, -1, 1).astype(jnp.int32))
        state = state._replace(board_history=board_history)
        # check PSK
        hash_ = _compute_hash(state)
        state = state._replace(hash_history=state.hash_history.at[state.step_count].set(hash_))
        state = state._replace(is_psk=_is_psk(state))
        # increment turns
        state = state._replace(step_count=state.step_count + 1)
        return state

    def observe(self, state: GameState, color: Optional[Array] = None) -> Array:
        if color is None:
            color = state.color
        my_sign, _ = _signs(color)

        def _make(i):
            c = jnp.int32([1, -1])[i % 2] * my_sign
            return state.board_history[i // 2] == c

        log = jax.vmap(_make)(jnp.arange(self.history_length * 2, dtype=jnp.int32))
        color = jnp.full_like(log[0], color)  # b = 0, w = 1
        return jnp.vstack([log, 1 - color, color]).transpose().reshape((self.size, self.size, -1))

    def legal_action_mask(self, state: GameState) -> Array:
        # some logic is inspired by OpenSpiel's Go implementation
        is_empty = state.board == 0
        my_sign, opp_sign = _signs(state.color)
        num_pseudo, idx_sum, idx_squared_sum = _count(state, self.size)
        chain_ix = jnp.abs(state.board) - 1
        in_atari = (idx_sum[chain_ix] ** 2) == idx_squared_sum[chain_ix] * num_pseudo[chain_ix]
        has_liberty = (state.board * my_sign > 0) & ~in_atari
        can_kill = (state.board * opp_sign > 0) & in_atari

        def is_adj_ok(xy):
            adj_ixs = _adj_ixs(xy, self.size)
            on_board = adj_ixs != -1
            return (on_board & (is_empty[adj_ixs] | can_kill[adj_ixs] | has_liberty[adj_ixs])).any()

        mask = is_empty & jax.vmap(is_adj_ok)(jnp.arange(self.size**2, dtype=jnp.int32))
        mask = lax.select(state.ko == -1, mask, mask.at[state.ko].set(False))
        return jnp.append(mask, True)  # pass is always legal

    def is_terminal(self, state: GameState) -> Array:
        two_consecutive_pass = state.consecutive_pass_count >= 2
        timeover = self.max_termination_steps <= state.step_count
        return two_consecutive_pass | state.is_psk | timeover

    def rewards(self, state: GameState) -> Array:
        scores = _count_scores(state, self.size)
        is_black_win = scores[0] - self.komi > scores[1]
        rewards = lax.select(is_black_win, jnp.float32([1, -1]), jnp.float32([-1, 1]))
        to_play = state.color
        rewards = lax.select(state.is_psk, jnp.float32([-1, -1]).at[to_play].set(1.0), rewards)
        rewards = lax.select(self.is_terminal(state), rewards, jnp.zeros(2, dtype=jnp.float32))
        return rewards


def _apply_pass(state: GameState) -> GameState:
    return state._replace(consecutive_pass_count=state.consecutive_pass_count + 1)


def _apply_action(state: GameState, action, size) -> GameState:
    state = state._replace(consecutive_pass_count=jnp.int32(0))
    my_sign, opp_sign = _signs(state.color)

    # remove killed stones
    adj_ixs = _adj_ixs(action, size)
    adj_ids = state.board[adj_ixs]
    num_pseudo, idx_sum, idx_squared_sum = _count(state, size)
    chain_ix = jnp.abs(adj_ids) - 1
    is_atari = (idx_sum[chain_ix] ** 2) == idx_squared_sum[chain_ix] * num_pseudo[chain_ix]
    single_liberty = (idx_squared_sum[chain_ix] // idx_sum[chain_ix]) - 1
    is_killed = (adj_ixs != -1) & (adj_ids * opp_sign > 0) & is_atari & (single_liberty == action)
    surrounded_stones = (state.board[:, None] == adj_ids) & (is_killed[None, :])
    num_captured = jnp.count_nonzero(surrounded_stones).astype(jnp.int32)
    ko_ix = jnp.nonzero(is_killed, size=1)[0][0].astype(jnp.int32)
    ko_may_occur = ((adj_ixs == -1) | (state.board[adj_ixs] * opp_sign > 0)).all()
    state = state._replace(
        board=jnp.where(surrounded_stones.any(axis=-1), 0, state.board),
        num_captured=state.num_captured.at[state.color].add(num_captured),
        ko=lax.select(ko_may_occur & (num_captured == 1), adj_ixs[ko_ix], jnp.int32(-1)),
    )

    # set stone
    state = state._replace(board=state.board.at[action].set((action + 1) * my_sign))

    # merge adjacent chains
    is_my_chain = state.board[adj_ixs] * my_sign > 0
    should_merge = (adj_ixs != -1) & is_my_chain
    new_id = state.board[action]
    tgt_ids = state.board[adj_ixs]
    smallest_id = jnp.min(jnp.where(should_merge, jnp.abs(tgt_ids), 9999))
    smallest_id = jnp.minimum(jnp.abs(new_id), smallest_id) * my_sign
    mask = (state.board == new_id) | (should_merge[None, :] & (state.board[:, None] == tgt_ids[None, :])).any(axis=-1)
    state = state._replace(board=jnp.where(mask, smallest_id, state.board))

    return state


def _count(state: GameState, size):
    board = jnp.abs(state.board)
    is_empty = board == 0
    idx_sum = jnp.where(is_empty, jnp.arange(1, size**2 + 1, dtype=jnp.int32), 0)
    idx_squared_sum = jnp.where(is_empty, jnp.arange(1, size**2 + 1, dtype=jnp.int32) ** 2, 0)

    def _count_neighbor(xy):
        adj_ixs = _adj_ixs(xy, size)
        on_board = adj_ixs != -1
        return (
            jnp.where(on_board, is_empty[adj_ixs], 0).sum(),
            jnp.where(on_board, idx_sum[adj_ixs], 0).sum(),
            jnp.where(on_board, idx_squared_sum[adj_ixs], 0).sum(),
        )

    idx = jnp.arange(size**2, dtype=jnp.int32)
    num_pseudo, idx_sum, idx_squared_sum = jax.vmap(_count_neighbor)(idx)

    def count_all(x):
        return (
            jnp.where(board == x + 1, num_pseudo, 0).sum(),
            jnp.where(board == x + 1, idx_sum, 0).sum(),
            jnp.where(board == x + 1, idx_squared_sum, 0).sum(),
        )

    return jax.vmap(count_all)(idx)


def _signs(color):
    return jnp.int32([[1, -1], [-1, 1]])[color]  # (my_sign, opp_sign)


def _adj_ixs(xy, size):
    dx, dy = jnp.int32([-1, +1, 0, 0]), jnp.int32([0, 0, -1, +1])
    xs, ys = xy // size + dx, xy % size + dy
    on_board = (0 <= xs) & (xs < size) & (0 <= ys) & (ys < size)
    return jnp.where(on_board, xs * size + ys, -1)  # -1 if out of board


def _compute_hash(state: GameState):
    board = jnp.clip(state.board, -1, 1)
    to_reduce = ZOBRIST_BOARD[board, jnp.arange(board.shape[-1], dtype=jnp.int32)]
    return lax.reduce(to_reduce, 0, lax.bitwise_xor, (0,))


def _is_psk(state: GameState):
    not_passed = state.consecutive_pass_count == 0
    curr_hash = state.hash_history[state.step_count]
    has_same_hash = (curr_hash == state.hash_history).all(axis=-1).sum() > 1
    return not_passed & has_same_hash


def _count_scores(state: GameState, size):
    def calc_point(c):
        return _count_ji(state, c, size) + jnp.count_nonzero(state.board * c > 0)

    return jax.vmap(calc_point)(jnp.int32([1, -1]))


def _count_ji(state: GameState, color: int, size: int):
    board = jnp.clip(state.board * color, -1, 1)  # my stone: 1, opp stone: -1
    adj_mat = jax.vmap(_adj_ixs, in_axes=(0, None))(jnp.arange(size**2, dtype=jnp.int32), size)  # (size**2, 4)

    def fill_opp(x):
        b, _ = x
        # true if empty and adjacent to opponent's stone
        mask = (b == 0) & ((adj_mat != -1) & (b[adj_mat] == -1)).any(axis=1)
        return jnp.where(mask, -1, b), mask.any()

    board, _ = lax.while_loop(lambda x: x[1], fill_opp, (board, True))
    return (board == 0).sum()


@dataclass
class State(core.State):
    current_player: Array = jnp.int32(0)
    rewards: Array = jnp.float32([0.0, 0.0])
    terminated: Array = jnp.bool_(False)
    truncated: Array = jnp.bool_(False)
    legal_action_mask: Array = jnp.ones(19 * 19 + 1, dtype=jnp.bool_)
    observation: Array = jnp.zeros((19, 19, 17), dtype=jnp.bool_)
    _step_count: Array = jnp.int32(0)
    _player_order: Array = jnp.int32([0, 1])  # [0, 1] or [1, 0]
    _x: GameState = GameState()
    step_count: Array = jnp.int32(0)

    @property
    def _size(self) -> int:
        return int(jnp.sqrt(self._x.board.shape[-1]).astype(jnp.int32))

    @property
    def env_id(self) -> core.EnvId:
        return f"go_{self._size}x{self._size}"  # type: ignore


class _Go(core.Env):
    def __init__(
        self,
        *,
        size: int = 19,
        komi: float = 7.5,
        history_length: int = 8,
        max_terminal_steps: Optional[int] = None,
    ):
        super().__init__()
        assert isinstance(size, int)
        self._game = Game(
            size=size,
            komi=komi,
            history_length=history_length,
            max_termination_steps=max_terminal_steps,
        )

    def _init(self, key: PRNGKey) -> State:
        _player_order = jnp.array([0, 1], dtype=jnp.int32)
        x = self._game.init()
        size = self._game.size
        return State(  # type:ignore
            current_player=_player_order[x.color],
            legal_action_mask=jnp.ones(size * size + 1, dtype=jnp.bool_),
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
            rewards=self._game.rewards(x)[state._player_order],
            terminated=self._game.is_terminal(x),
            _x=x,
            step_count=state.step_count + 1,
        )

    def _observe(self, state: core.State, player_id: Array) -> Array:
        assert isinstance(state, State)
        curr_color = state._x.color
        my_turn = jax.lax.select(player_id == state.current_player, curr_color, 1 - curr_color)
        return self._game.observe(state._x, my_turn).astype(jnp.float32)

    @property
    def id(self) -> core.EnvId:
        return f"go_{int(self._game.size)}x{int(self._game.size)}"  # type: ignore

    @property
    def version(self) -> str:
        return "v1"

    @property
    def num_players(self) -> int:
        return 2


class Go9x9:
    def __init__(self, gamma=1.0):
        self._env = _Go(size=9, komi=7)
        self._gamma = gamma
        self._step_fn = jax.jit(self._env.step)
        self.max_depth = 168
        self.board_size = self._env._game.size
        self.history_length = self._env._game.history_length

    def init(self):
        gamestate = self._env.init(jax.random.PRNGKey(0))
        return gamestate.replace(current_player=jnp.zeros_like(gamestate.current_player))

    def step(self, gamestate, action):
        return self._step_fn(gamestate, action)

    def sample_sym(self, obs, lam, probs, random_key):
        x = obs
        x_flipped = jnp.flip(x[..., :-2], axis=0)
        all_obs = jnp.stack(
            [jnp.rot90(x[..., :-2], k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(x_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        )  # (8, size, size, 2*history_length)

        lam_spatial = lam[:-1].reshape(self.board_size, self.board_size)  # (size, size)
        lam_flipped = jnp.flip(lam_spatial, axis=0)
        lam_boards = jnp.stack(
            [jnp.rot90(lam_spatial, k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(lam_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        ).reshape(8, self.board_size**2)  # (8, size*size)
        all_lams = jnp.concatenate([lam_boards, lam[-1:][None].repeat(8, axis=0)], axis=-1)

        probs_spatial = probs[:-1].reshape(self.board_size, self.board_size)  # (size, size)
        probs_flipped = jnp.flip(probs_spatial, axis=0)
        probs_boards = jnp.stack(
            [jnp.rot90(probs_spatial, k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(probs_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        ).reshape(8, self.board_size**2)  # (8, size*size)
        all_probs = jnp.concatenate([probs_boards, probs[-1:][None].repeat(8, axis=0)], axis=-1)

        idx = jax.random.randint(random_key, (), 0, 8)

        new_obs = jnp.concatenate([all_obs[idx], obs[..., -2:]], axis=-1)
        new_lam = all_lams[idx]
        new_probs = all_probs[idx]

        return new_obs, new_lam, new_probs

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def n_actions(self) -> int:
        return self._env.num_actions
