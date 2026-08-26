import math
import pathlib
import re

import equinox as eqx
import humanize
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np


def tree_size(b: int, h: int) -> int:
    return (b ** (h + 1) - 1) // (b - 1)


def log_array(x: jax.Array, name: str | None = None) -> None:
    if name is None:
        name = ""
    else:
        name += ": "
    jax.debug.print(name + "{x}", x=x, ordered=True)


@eqx.filter_jit
def get_batches(data, random_key, batch_size, drop_last):
    if not drop_last:
        raise NotImplementedError

    n_samples = jtu.tree_leaves(data)[0].shape[0]
    n_batches = math.floor(n_samples / batch_size)

    idx = jax.random.permutation(random_key, jnp.arange(n_samples))[: n_batches * batch_size]
    return jax.tree.map(lambda x: x[idx].reshape(n_batches, batch_size, *x.shape[1:]), data)


def get_batches_numpy(data, rng, batch_size, drop_last):
    if not drop_last:
        raise NotImplementedError

    n_samples = jtu.tree_leaves(data)[0].shape[0]
    n_batches = math.floor(n_samples / batch_size)

    idx = rng.permutation(n_samples)[: n_batches * batch_size]
    return jax.tree.map(lambda x: x[idx].reshape(n_batches, batch_size, *x.shape[1:]), data)


def comb(x, y):
    def scan_body(carry, values):
        n, d = values
        carry = (carry * n) // d

        return carry, None

    y = max(y, x - y)

    nd = jnp.concatenate(
        (
            jnp.arange(y + 2, x + 1, dtype=jnp.int32)[:, None],
            jnp.arange(2, x - y + 1, dtype=jnp.int32)[:, None],
        ),
        axis=1,
    )

    bc, *_ = jax.lax.scan(scan_body, jnp.array(y + 1, dtype=jnp.int32), nd)

    return bc


def take(x, y):
    return jax.tree.map(lambda a: a[y], x)


def where(cond, x, y):
    return jax.tree.map(lambda a, b: jnp.where(cond, a, b), x, y)


def normalize_probs(probs: jax.Array, axis: int = -1) -> jax.Array:
    probs_sum = jnp.sum(probs, axis=axis, keepdims=True)
    probs = jnp.where(probs_sum == 0.0, 0.0, probs / probs_sum)
    return probs


def get_num_params(model: eqx.Module) -> int:
    filterd = eqx.filter(model, eqx.is_inexact_array)
    sizes = jax.tree.map(lambda x: np.prod(x.shape), filterd)
    x = int(np.sum(jtu.tree_leaves(sizes)))
    return x, humanize.metric(x)


def uniform_fractions(n: int) -> np.ndarray:
    """Fractions for uniform interpolation: 1/n, 2/n, ..., n/n (excludes 0, includes 1)."""
    if n <= 0:
        return np.array([], dtype=np.float64)
    return np.arange(1, n + 1, dtype=np.float64) / float(n)


def sort_files_by_trailing_number(directory_path, prefix, extension="eqx"):
    dir_path = pathlib.Path(directory_path)
    all_matching_files = dir_path.glob(f"{prefix}*.{extension}")

    pattern = re.compile(rf"(\d+)\.{extension}$")

    valid_files = []
    for f in all_matching_files:
        match = pattern.search(f.name)
        if match:
            valid_files.append((f, int(match.group(1))))

    valid_files.sort(key=lambda x: x[1])

    return [f[0] for f in valid_files]


def get_activation(name: str):
    """Returns the jax.nn function matching the string name."""
    try:
        return getattr(jax.nn, name.lower())
    except AttributeError:
        raise ValueError(f"Activation '{name}' not found in jax.nn")


@eqx.filter_jit
def play_moves(seq, env):
    s = env.init()
    return jax.lax.scan(lambda s, a: (env.step(s, a - 1), None), s, seq)[0]


def printv(*args, **kwargs):
    others, v = args[:-1], args[-1]
    return print(*others, **kwargs) if v else None
