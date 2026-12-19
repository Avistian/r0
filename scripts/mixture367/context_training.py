"""A matched extra pass over the context-only #367 draw, using synthetic inputs only."""

import numpy as np


def draw(physical, seed, policy):
    """The length stream cannot change table order, query partition or class mapping."""
    if policy not in ("fixed", "varied"):
        raise ValueError("unexpected context policy")
    if not physical or len(physical) % 16:
        raise ValueError("expected complete groups of four batches")
    inputs = np.random.default_rng([36791, seed])
    order = inputs.permutation(len(physical))
    windows = inputs.integers(4, size=len(physical))
    counts = np.ones(len(physical) // 4, dtype=int)
    if policy == "varied":
        lengths = np.random.default_rng([36792, seed])
        for batch in range(0, len(counts), 4):
            counts[batch : batch + 4] = lengths.permutation((1, 1, 2, 4))
    return [
        dict(physical[j], window=int(windows[i]), context_windows=int(counts[i // 4]))
        for i, j in enumerate(order)
    ]
