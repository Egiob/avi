from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp

HEIGHT = 6  # number of rows
WIDTH = 7  # number of columns


class BitboardMasks(NamedTuple):
    bottom_masks: jnp.ndarray
    top_masks: jnp.ndarray
    bottom_const: jnp.ndarray
    top_const: jnp.ndarray
    col_masks: jnp.ndarray


@lru_cache(maxsize=1)
def get_masks() -> BitboardMasks:
    """Computes bitboards lazily using Python ints, then converts to JAX arrays."""

    if jax.config.read("jax_enable_x64") is False:
        raise RuntimeError("JAX must be configured with jax_enable_x64=True to use Connect4 bitboards.")
    bottom_list = []
    top_list = []
    col_list = []

    for col in range(WIDTH):
        shift = col * (HEIGHT + 1)
        bottom = 1 << shift
        top = 1 << (shift + (HEIGHT - 1))
        col_mask = ((1 << HEIGHT) - 1) << shift

        bottom_list.append(bottom)
        top_list.append(top)
        col_list.append(col_mask)

    # Lazily instantiate JAX arrays after jax_enable_x64 has been configured
    bottom_masks = jnp.asarray(bottom_list, dtype=jnp.uint64)
    top_masks = jnp.asarray(top_list, dtype=jnp.uint64)
    col_masks = jnp.asarray(col_list, dtype=jnp.uint64)

    bottom_const = jnp.bitwise_or.reduce(bottom_masks)
    top_const = jnp.bitwise_or.reduce(top_masks)

    return BitboardMasks(
        bottom_masks=bottom_masks,
        top_masks=top_masks,
        bottom_const=bottom_const,
        top_const=top_const,
        col_masks=col_masks,
    )


def column_mask(col: int):
    return get_masks().col_masks[col]


def bottom_mask(col: int):
    return get_masks().bottom_masks[col]


def top_mask(col: int):
    return get_masks().top_masks[col]


def can_play(mask, col: int):
    return (mask & top_mask(col)) == jnp.uint64(0)


# Module-level lazy attribute loading (PEP 562)
def __getattr__(name: str):
    masks = get_masks()
    mapping = {
        "BOTTOM_MASKS": masks.bottom_masks,
        "TOP_MASKS": masks.top_masks,
        "BOTTOM_CONST": masks.bottom_const,
        "TOP_CONST": masks.top_const,
        "COL_MASKS": masks.col_masks,
    }
    if name in mapping:
        return mapping[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def play_move(position, mask, col):
    """
    Play a move in column `col`.

    position: bitboard for current player's stones (1 where current player has stone)
    mask: global occupancy bitboard (1 where any stone exists)
    col: integer 0..WIDTH-1

    Returns: (new_position, new_mask, new_moves_incremented_position)
    The play logic follows the description:
    - flip current and opponent stones: position ^= mask
    - add the bottom_mask to mask using mask |= mask + bottom_mask(col)

    """
    # flip current & opponent stones for turn swap
    new_position = position ^ mask

    # compute column addition: this computes the lowest free cell in that column
    b = bottom_mask(col)
    # mask + b will carry through occupied bits to set the next free bit in the column,
    # then OR with mask to record it as occupied.
    new_mask = mask | (mask + b)  # uint64 arithmetic; wraps naturally

    return new_position, new_mask


def position_key(position, mask):
    return jnp.uint64(position + mask + get_masks().bottom_const)


def is_draw(mask):
    top = get_masks().top_const
    return (mask & top) == top


def alignment(pos):
    """Return True if `pos` contains any 4-in-a-row (Connect-4 win)."""

    # All shifts as constants
    shifts = jnp.array([HEIGHT + 1, HEIGHT, HEIGHT + 2, 1], dtype=jnp.uint64)

    def check_shift(pos, shift):
        """Check for 4-alignment in given direction shift."""
        m = pos & (pos >> shift)
        cond = m & (m >> (2 * shift))
        return cond

    # Vectorized over all shifts
    checks = jax.vmap(check_shift, in_axes=(None, 0))(pos, shifts)
    # Equivalent to logical OR over directions
    return jnp.any(checks)


def is_winning(pos, mask, col):
    pos |= mask + bottom_mask(col) & column_mask(col)
    return alignment(pos)


class Connect4State(NamedTuple):
    rewards: jax.Array
    terminated: jax.Array
    observation: jax.Array
    legal_action_mask: jax.Array
    current_player: jax.Array
    step_count: jax.Array
    position: jax.Array
    mask: jax.Array
    key: jax.Array


class Connect4:
    def __init__(self, gamma=1.0):
        self._gamma = gamma
        self.max_depth = WIDTH * HEIGHT + 1

    @property
    def gamma(self):
        return self._gamma

    @property
    def n_actions(self):
        return WIDTH

    def init(self):
        pos = jnp.uint64(0)
        mask = jnp.uint64(0)
        key = position_key(pos, mask)
        rewards = jnp.array([0.0, 0.0], dtype=jnp.float32)
        gamestate = Connect4State(
            rewards=rewards,
            terminated=jnp.array(False),
            observation=key,
            legal_action_mask=jnp.ones(WIDTH, dtype=bool),
            current_player=jnp.array(0, dtype=jnp.uint8),
            position=pos,
            mask=mask,
            key=key,
            step_count=0,
        )

        return gamestate

    def step(self, gamestate, action):
        new_pos, new_mask = play_move(gamestate.position, gamestate.mask, action)
        key = position_key(new_pos, new_mask)
        win = is_winning(gamestate.position, gamestate.mask, action)
        draw = is_draw(new_mask)
        rewards = jnp.where(
            win,
            jnp.array(
                [1.0, -1.0],
                dtype=jnp.float32,
            ),
            jnp.array(
                [0.0, 0.0],
                dtype=jnp.float32,
            ),
        )
        rewards = jnp.where(gamestate.current_player == 0, rewards, -rewards)
        terminated = win | gamestate.terminated | draw

        legal_action_mask = jax.vmap(lambda c: can_play(new_mask, c))(jnp.arange(WIDTH))
        legal_action_mask = jnp.where(terminated, jnp.ones_like(legal_action_mask), legal_action_mask)

        new_state = Connect4State(
            rewards=rewards,
            terminated=terminated,
            observation=key,
            legal_action_mask=legal_action_mask,
            current_player=1 - gamestate.current_player,
            position=new_pos,
            mask=new_mask,
            key=key,
            step_count=gamestate.step_count + 1,
        )

        terminal_state = gamestate._replace(
            rewards=jnp.zeros_like(gamestate.rewards),
            terminated=jnp.array(True),
        )

        state = jax.tree_util.tree_map(
            lambda x, y: jnp.where(gamestate.terminated, x, y),
            terminal_state,
            new_state,
        )

        return state

    def sample_sym(self, obs, lam, probs, random_key):
        x = obs
        if x.shape == (6, 7, 2):
            x1 = x.astype(jnp.float32)
        else:
            x1 = key_to_board(x, fix_color=False)
            x1 = jnp.stack([x1 == 1, x1 == 2], axis=-1).astype(jnp.float32)

        x_flipped = jnp.flip(x1, axis=1)
        all_obs = jnp.stack([x1, x_flipped], axis=0)

        lam_flipped = jnp.flip(lam, axis=0)
        probs_flipped = jnp.flip(probs, axis=0)

        all_lams = jnp.stack([lam, lam_flipped], axis=0)

        all_probs = jnp.stack([probs, probs_flipped], axis=0)

        idx = jax.random.randint(random_key, (), 0, 2)

        new_obs = all_obs[idx]
        new_lam = all_lams[idx]
        new_probs = all_probs[idx]

        return new_obs, new_lam, new_probs


def highest_bit_mask_8(x):
    x = x.astype(jnp.uint64)
    x = x >> 1
    x |= x >> 1
    x |= x >> 2
    x |= x >> 4
    return x


def key_to_board(k, fix_color=True):
    values = jnp.zeros((WIDTH, HEIGHT), dtype=jnp.int32)

    for col in range(WIDTH):
        shift = col * (HEIGHT + 1)
        col_mask = column_mask(col)
        col_mask |= col_mask << 1  # include sentinel bit
        col_byte = (col_mask & k) >> shift
        highest_bit = highest_bit_mask_8(col_byte)

        for i in range(HEIGHT):
            b = (col_byte >> i) & 1
            m = (highest_bit >> i) & 1
            x = jnp.where(b, 1, 2)
            x = jnp.where(m, x, 0)
            values = values.at[col, HEIGHT - 1 - i].set(x)

    values = values.T

    if fix_color:
        cp = (values != 0).sum() % 2
        inversed_values = jnp.where(values == 1, 2, values)
        inversed_values = jnp.where(values == 2, 1, inversed_values)
        values = jnp.where(cp == 0, values, inversed_values)

    return values


@jax.jit
def horizontal_mirror(key):
    bits_per_column = HEIGHT + 1
    mirrored = jnp.uint64(0)
    for c in range(WIDTH):
        # extract column c
        col_bits = (key >> (c * bits_per_column)) & ((1 << bits_per_column) - 1)
        # put it in mirrored position
        mirrored |= col_bits << ((WIDTH - 1 - c) * bits_per_column)
    return mirrored
