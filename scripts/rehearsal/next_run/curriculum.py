"""Short, explicitly paired timing checks. This inventory never counts toward pretraining."""

import hashlib
import json
from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from graph_supply import (
    demand,
    observation,
    relay,
    size_law,
    variable,
    variable_pool,
)

from . import packing

VERSION = "paired-law-c128m6-v2"
ARMS = ("current", "shuffled", "gradual")


@lru_cache(maxsize=3)
def heights(stage):
    """Tilt a table distribution once, before the first generator request.

    Use the same monotone midrank projection as the offline study. Fit it
    to the shape law, independent of the widths or a particular finite draw.
    """
    from rehearsal import height

    cap = demand.STAGES["ABC".index(stage)]
    mass = size_law.heights(observation.RECIPE, cap)
    hist = {n: round(float(p) * 10**13) for n, p in enumerate(mass) if p > 0}
    projected = height.allocate(hist, cap, height.TARGET[stage])
    out = np.zeros_like(mass)
    for n, new in projected.items():
        out[new] += mass[n]
    out.flags.writeable = False
    return out


def _draw(case, rng):
    from rehearsal import width

    stage = case.stage
    current = case.arm == "current"
    p = size_law.heights(case.recipe, getattr(case, "cap", 4096)) if current else heights(stage)
    n_cdf = variable._cdf(p)
    f_cdf = variable._cdf(size_law.widths(case.recipe))
    gain = 0 if current else width.GAIN[stage]
    first = True
    while True:
        n = bisect_right(n_cdf, rng.random())
        f = bisect_right(f_cdf, rng.random())
        if gain and rng.random() > 0.25:
            f += round(gain * rng.uniform(0.25, 1.75) * (512 - f) / 512)
        # One draw per group biases tables toward large microbatches. Account
        # for the entire size transformation before correcting by 1/b.
        b = packing.capacity(n, f)[0]
        if first:
            first = False
            yield n, f, int(rng.integers(1, b + 1))
        elif rng.random() * b < 1:
            yield n, f, b


def groups(case):
    from rehearsal import ramp

    rng = np.random.default_rng([368225, case.seed])
    role = case.role
    out = []
    for head in (False, True):
        slots = [s for s in range(case.count) if bool(role(s)[1]) == head]
        rng.shuffle(slots)
        first = 0
        for n, f, b in _draw(case, rng):
            out.append(variable.Group(n, f, tuple(slots[first : first + b])))
            first += b
            if first >= len(slots):
                break
    shapes = [(g.rows, g.width, len(g.slots)) for g in out]
    order = ramp.order(shapes, seed=case.seed, gradual=case.arm == "gradual")
    return [out[i] for i in order]


class _Medium:
    batch_version = packing.VERSION

    def capacity(self, n, f):
        return packing.select(n, f).batch

    def schedule(self, group):
        return packing.select(group.rows, group.width, batch=len(group.slots))

    def series(self):
        return groups(self)


@dataclass(frozen=True)
class Early(_Medium, variable_pool.Screened):
    arm: str = "current"
    page_bytes = packing.page(4096)


@dataclass(frozen=True)
class Late(_Medium, variable_pool.BalancedTall):
    arm: str = "current"


def digest(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


class Trial(relay.Series):
    """Ordinary ready-first dispatch within phases, with three fixed phase budgets."""

    def __init__(self, case):
        super().__init__((case,))
        records = [(g.rows, g.width, g.slots) for g in self.groups]
        self.inventory = digest(sorted(records))
        self.order = digest(records)
        seen = 0
        centers = []
        for g in self.groups:
            centers.append((seen + len(g.slots) / 2) / case.count)
            seen += len(g.slots)
        self.limits = tuple(bisect_right(centers, t) for t in (0.30, 0.60, 1.0))
        if seen != case.count or len(set((0, *self.limits))) != 4:
            raise ValueError("incomplete phase coverage")

    def pick(self, position, ready):
        gid = super().pick(position, ready)
        if gid is None:
            return None
        stage = bisect_right(self.limits, position)
        return gid if bisect_right(self.limits, gid) == stage else None


def trial(stage, arm, *, cores=64):
    """Reuse the first rehearsal address range deliberately, with a new shape seed stream."""
    from rehearsal import plan

    if stage not in plan.TARGET or arm not in ARMS:
        raise ValueError("unknown curriculum check")
    source = plan.case(plan.selected(stage)[0], cores)
    fields = dict(asdict(source), arm=arm, pages=64)
    case = Early(**fields) if stage == "A" else Late(**fields)
    return Trial(case)
