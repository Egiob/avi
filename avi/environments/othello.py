from typing import NamedTuple

import jax
import jax.numpy as jnp
import pgx.core as core
from pgx._src.struct import dataclass
from pgx._src.types import Array, PRNGKey

FALSE = jnp.bool_(False)
TRUE = jnp.bool_(True)


class GameState(NamedTuple):
    turn: Array = jnp.int32(0)
    # 8x8 board
    # [[ 0,  1,  2,  3,  4,  5,  6,  7],
    #  [ 8,  9, 10, 11, 12, 13, 14, 15],
    #  [16, 17, 18, 19, 20, 21, 22, 23],
    #  [24, 25, 26, 27, 28, 29, 30, 31],
    #  [32, 33, 34, 35, 36, 37, 38, 39],
    #  [40, 41, 42, 43, 44, 45, 46, 47],
    #  [48, 49, 50, 51, 52, 53, 54, 55],
    #  [56, 57, 58, 59, 60, 61, 62, 63]]
    board: Array = jnp.zeros(64, jnp.int32)
    passed: Array = jnp.bool_(False)


@dataclass
class State(core.State):
    current_player: Array = jnp.int32(0)
    observation: Array = jnp.zeros((8, 8, 2), dtype=jnp.bool_)
    rewards: Array = jnp.float32([0.0, 0.0])
    terminated: Array = FALSE
    truncated: Array = FALSE
    legal_action_mask: Array = jnp.ones(64 + 1, dtype=jnp.bool_)
    step_count: Array = jnp.int32(0)
    _step_count: Array = jnp.int32(0)
    _x: GameState = GameState()

    @property
    def env_id(self) -> core.EnvId:
        return "othello"


class _Othello(core.Env):
    def __init__(self):
        super().__init__()

    def _init(self, key: PRNGKey) -> State:
        return _init(key)

    def _step(self, state: core.State, action: Array, key) -> State:
        del key
        assert isinstance(state, State)
        return _step(state, action)

    def _observe(self, state: core.State, player_id: Array) -> Array:
        assert isinstance(state, State)
        return _observe(state, player_id)

    @property
    def id(self) -> core.EnvId:
        return "othello"

    @property
    def version(self) -> str:
        return "v0"

    @property
    def num_players(self) -> int:
        return 2


# fmt:off
LR_MASK = jnp.array([
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1, 0], dtype=jnp.bool_)
UD_MASK = jnp.array([
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0], dtype=jnp.bool_)
# fmt:on
SIDE_MASK = LR_MASK & UD_MASK


def _init(key) -> State:
    current_player = jnp.int32(0)
    return State(
        current_player=current_player,
        _x=GameState(
            turn=0,
            board=jnp.zeros(64, dtype=jnp.int32).at[28].set(1).at[35].set(1).at[27].set(-1).at[36].set(-1),
        ),
        legal_action_mask=jnp.zeros(64 + 1, dtype=jnp.bool_)
        .at[19]
        .set(TRUE)
        .at[26]
        .set(TRUE)
        .at[37]
        .set(TRUE)
        .at[44]
        .set(TRUE),
    )  # type: ignore


def _step(state, action):
    board = state._x.board
    my = board > 0
    opp = board < 0

    # updates at out-of-bounds indices will be skipped:
    # https://jax.readthedocs.io/en/latest/notebooks/Common_Gotchas_in_JAX.html#out-of-bounds-indexing
    # Therefore, there is no need to ignore the path action
    pos = jnp.zeros(64, dtype=jnp.bool_).at[action].set(TRUE)

    shifts = jnp.array([1, -1, 8, -8, 7, -7, 9, -9])
    masks = jnp.array(
        [
            LR_MASK,
            LR_MASK,
            UD_MASK,
            UD_MASK,
            SIDE_MASK,
            SIDE_MASK,
            SIDE_MASK,
            SIDE_MASK,
        ]
    )

    def _shift(i, rev):
        tmp = _check_line(pos, opp, shifts[i], masks[i])
        return jax.lax.cond(
            (jnp.roll(tmp, shifts[i]) & my).any(),
            lambda: rev | tmp,
            lambda: rev,
        )

    rev = jax.lax.fori_loop(0, 8, _shift, jnp.zeros(64, dtype=jnp.bool_))
    my ^= pos | rev
    opp ^= rev
    emp = ~(my | opp)

    def _make_legal(i, legal):
        # NOT _check_line(my, opp, shifts[i], masks[i])
        # because this generates a legal action for the next turn
        tmp = _check_line(opp, my, shifts[i], masks[i])
        tmp = jnp.roll(tmp, shifts[i]) & emp
        return legal | tmp

    legal_action = jax.lax.fori_loop(0, 8, _make_legal, jnp.zeros(64, dtype=jnp.bool_))

    reward, terminated = jax.lax.cond(
        ((jnp.count_nonzero(my | opp) == 64) | ~opp.any() | (state._x.passed & (action == 64))),
        lambda: (_get_reward(my, opp, state.current_player), TRUE),
        lambda: (jnp.zeros(2, jnp.float32), FALSE),
    )

    return state.replace(
        current_player=1 - state.current_player,
        _x=GameState(
            turn=1 - state._x.turn,
            board=-jnp.where(jnp.int32(opp), -1, jnp.int32(my)),
            passed=action == 64,
        ),
        legal_action_mask=state.legal_action_mask.at[:64].set(legal_action).at[64].set(~legal_action.any()),
        rewards=reward,
        terminated=terminated,
        step_count=state.step_count + 1,
    )


def _check_line(pos, opp, shift, mask):
    _opp = opp & mask
    result = _opp & jnp.roll(pos, shift)
    result |= _opp & jnp.roll(result, shift)
    result |= _opp & jnp.roll(result, shift)
    result |= _opp & jnp.roll(result, shift)
    result |= _opp & jnp.roll(result, shift)
    result |= _opp & jnp.roll(result, shift)
    return result


def _get_reward(my, opp, curr_player):
    my = jnp.count_nonzero(my)
    opp = jnp.count_nonzero(opp)
    winner = jax.lax.cond(my > opp, lambda: curr_player, lambda: 1 - curr_player)
    return jax.lax.cond(
        my == opp,
        lambda: jnp.zeros(2, jnp.float32),
        lambda: jnp.float32([-1, -1]).at[winner].set(1),
    )


def _observe(state, player_id) -> Array:
    board = jax.lax.cond(
        player_id == state.current_player,
        lambda: state._x.board.reshape((8, 8)),
        lambda: (state._x.board * -1).reshape((8, 8)),
    )

    def make(color):
        return board * color > 0

    return jnp.stack(jax.vmap(make)(jnp.int32([1, -1])), -1)


def _get_abs_board(state):
    return jax.lax.cond(state._x.turn == 0, lambda: state._x.board, lambda: state._x.board * -1)


class Othello:
    def __init__(self, gamma=1.0):
        self.env = _Othello()
        self._gamma = gamma

    def init(self) -> State:
        s0 = self.env.init(jax.random.PRNGKey(0))

        players_planes = jnp.stack(
            [
                jnp.ones_like(s0.observation[..., 0]) * (s0.current_player == 0),
                jnp.ones_like(s0.observation[..., 0]) * (s0.current_player == 1),
            ],
            -1,
        )
        obs = jnp.concatenate([s0.observation, players_planes], -1).astype(jnp.float32)
        return s0.replace(observation=obs)

    def step(self, state: core.State, action: Array) -> State:
        new_state = self.env.step(state, action, None)

        plane = jnp.ones_like(new_state.observation[..., 0])

        players_planes = jnp.stack(
            [
                plane * (new_state.current_player == 0),
                plane * (new_state.current_player == 1),
            ],
            -1,
        )

        new_obs = jnp.concatenate([new_state.observation, players_planes], -1).astype(jnp.float32)
        return new_state.replace(observation=new_obs)

    def sample_sym(self, obs, lam, probs, random_key):
        x = obs
        x_flipped = jnp.flip(x[..., :2], axis=0)
        all_obs = jnp.stack(
            [jnp.rot90(x[..., :2], k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(x_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        )  # (8, 8, 8, 2)

        lam_spatial = lam[:64].reshape(8, 8)
        lam_flipped = jnp.flip(lam_spatial, axis=0)
        lam_boards = jnp.stack(
            [jnp.rot90(lam_spatial, k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(lam_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        ).reshape(8, 64)  # (8, 64)
        all_lams = jnp.concatenate([lam_boards, lam[64:][None].repeat(8, axis=0)], axis=-1)

        probs_spatial = probs[:64].reshape(8, 8)
        probs_flipped = jnp.flip(probs_spatial, axis=0)
        probs_boards = jnp.stack(
            [jnp.rot90(probs_spatial, k=i, axes=(0, 1)) for i in range(4)]
            + [jnp.rot90(probs_flipped, k=i, axes=(0, 1)) for i in range(4)],
            axis=0,
        ).reshape(8, 64)  # (8, 64)
        all_probs = jnp.concatenate([probs_boards, probs[64:][None].repeat(8, axis=0)], axis=-1)

        idx = jax.random.randint(random_key, (), 0, 8)

        new_obs = jnp.concatenate([all_obs[idx], obs[..., 2:]], axis=-1)
        new_lam = all_lams[idx]
        new_probs = all_probs[idx]

        return new_obs, new_lam, new_probs

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def n_actions(self) -> int:
        return self.env.num_actions

    @property
    def max_depth(self) -> int:
        return 80
