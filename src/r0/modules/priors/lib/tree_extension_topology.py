"""Bounded tree shapes with internal nodes before terminal models."""

import numpy as np
from numpy.typing import NDArray


def tree_normal(
    rng: np.random.Generator, scale: float, size: tuple[int, ...], fp32: bool
) -> NDArray[np.float32 | np.float64]:
    if fp32:
        return rng.standard_normal(size, dtype=np.float32) * np.float32(scale)
    return rng.normal(0, scale, size)


def tree_branches(
    rng: np.random.Generator,
    size: tuple[int, int],
    scale: float,
    density: float,
    bound: float,
    temperatures: tuple[float, float],
    fp32: bool,
) -> tuple[
    NDArray[np.float32 | np.float64],
    NDArray[np.float32 | np.float64],
    NDArray[np.float32 | np.float64],
]:
    import math

    weights = tree_normal(rng, scale, size, fp32)
    count = size[0]
    if fp32:
        weights *= rng.random(size, dtype=np.float32) < np.float32(density)
        thresholds = (2 * rng.random(count, dtype=np.float32) - 1) * np.float32(bound)
        low, high = np.log(np.asarray(temperatures, dtype=np.float32))
        draws = np.exp(low + (high - low) * rng.random(count, dtype=np.float32))
    else:
        weights *= rng.random(size) < density
        thresholds = rng.uniform(-bound, bound, count)
        draws = np.exp(rng.uniform(math.log(temperatures[0]), math.log(temperatures[1]), count))
    return weights, thresholds, draws


def extension_topology(
    depth: int, *, pruned: bool, rng: np.random.Generator, fp32: bool = False
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]:
    """Keep a depth-length left spine; independently prune other branches at 1/2.

    Each eligible off-spine node draws once, in breadth-first order. The spine
    guarantees the requested maximum depth. Balanced mode consumes no randomness.
    Return internal children, all node depths, and each node's root-child side.
    """
    pending = [(0, 0, True)]
    children: dict[int, tuple[int, int]] = {}
    cursor = 0
    while cursor < len(pending):
        level, side, spine = pending[cursor]
        split = level < depth and (
            not pruned or spine or rng.random(dtype=np.float32 if fp32 else np.float64) < 0.5
        )
        if split:
            left = len(pending)
            children[cursor] = (left, left + 1)
            pending.extend(
                (
                    (level + 1, side or 1, spine),
                    (level + 1, side or 2, False),
                )
            )
        cursor += 1
    order = list(children) + [i for i in range(len(pending)) if i not in children]
    mapping = {old: new for new, old in enumerate(order)}
    return (
        tuple((mapping[left], mapping[right]) for left, right in children.values()),
        tuple(pending[i][0] for i in order),
        tuple(pending[i][1] for i in order),
    )
