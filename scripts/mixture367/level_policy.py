"""An opt-in intervention on nominal node sizes for the offline #367 graph pilot."""

from dataclasses import replace

import numpy as np

from . import coverage_policy

PILOT = range(59904, 60000)


def request(index: int, attempt: int) -> coverage_policy.Request:
    """Keep the original graph request, promoting up to eight category sizes before sampling."""
    base = coverage_policy.request(index, attempt)
    levels = list(base.levels)
    candidates = [i for i, size in enumerate(levels) if 1 < size <= 32]
    large = sum(size > 32 for size in levels)
    target = min(8, (len(candidates) + large + 3) // 4)
    if large >= target:
        return base
    rng = np.random.default_rng([36713, base.slot])
    selected = rng.choice(candidates, target - large, replace=False)
    for position in selected:
        levels[position] = int(rng.choice((64, 128, 256, 512)))
    return replace(base, levels=tuple(levels))
