"""Shape proposals for the second 1M run. No survey of labels or generator outcomes."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from graph_supply import campaign, curriculum, demand, observation, size_law, variable

from .next_run import curriculum as medium
from .next_run import packing

VERSION = "rising-million-v3"
SEED = 3691001
COUNTS = (900000, 70000, 30000)
LENGTHS = {
    "A": (10000, *([40000] * 22), 10000),
    "B": (*([2400] * 29), 400),
    "C": (*([1200] * 8), 800, 800, *([1200] * 13), 800, 1200, 1200),
}
# Endpoint means of the continuous, table-weighted proposal. The shape
# distribution is fixed for one window at its midpoint. All tails remain.
RANGES = {
    "A": ((575, 1225), (25, 35)),
    "B": ((4300, 7550), (35, 38)),
    "C": ((8500, 15750), (38, 44)),
}
# Two shape-only proposal numbers per window, regression then classification.
# Generate with selection() before booking. Never inspect a generator result.
PICKS = (
    "23605073357404166355765541446231130330001172053431616003374712230377701736070336"
    "77055705125065670542103276675105451602552045633525413140230362311565502001127011"
)
POLICY = dict(recipe=observation.RECIPE, balanced=True, measured=True, screened=True)


def windows():
    first = campaign.REHEARSAL
    i = 0
    for stage, total in zip("ABC", COUNTS, strict=True):
        if sum(LENGTHS[stage]) != total:
            raise ValueError("invalid moving curriculum budget")
        for count in LENGTHS[stage]:
            yield curriculum.Window(i, stage, first, count, SEED + i)
            first += count
            i += 1


def goal(w):
    key = "ABC".index(w.stage)
    done = w.first - campaign.REHEARSAL - sum(COUNTS[:key])
    t = (done + w.count / 2) / COUNTS[key]
    if not 0 < t < 1:
        raise ValueError("outside moving curriculum")
    return tuple(low + t * (high - low) for low, high in RANGES[w.stage])


def tilt(base, target):
    """Minimum KL adjustment to a one-dimensional discrete law at fixed mean."""
    p = np.asarray(base, dtype=np.float64)
    x = np.arange(len(p))
    indices = x[p > 0]
    if (
        not len(indices)
        or not indices[0] < target < indices[-1]
        or not np.isfinite(p).all()
        or np.any(p < 0)
    ):
        raise ValueError("unreachable target mean")
    u = (x - target) / (indices[-1] - indices[0])
    lo, hi = -64.0, 64.0
    for _ in range(48):
        beta = (lo + hi) / 2
        q = p * np.exp(u * beta)
        q /= q.sum()
        if (q * x).sum() < target:
            lo = beta
        else:
            hi = beta
    if not np.isclose((q * x).sum(), target, rtol=1e-10):
        raise ValueError("unresolved mean")
    return q


def _groups(slots, n_cdf, f_cdf, rng):
    rng.shuffle(slots)
    groups = []
    start = 0
    while start < len(slots):
        n = bisect_right(n_cdf, rng.random())
        f = bisect_right(f_cdf, rng.random())
        b = packing.capacity(n, f)[0]
        if start == 0:
            b = int(rng.integers(1, b + 1))
        elif rng.random() * b >= 1:
            continue
        groups.append(variable.Group(n, f, tuple(slots[start : start + b])))
        start += b
    return groups


def discrepancy(groups, target):
    # Score the shape draw before assigning it to any generator. Penalize
    # deviations on each axis and an accidental concentration of tall AND wide.
    count = sum(len(g.slots) for g in groups)
    n, f = target
    rows = sum(len(g.slots) * g.rows for g in groups) / (n * count)
    width = sum(len(g.slots) * g.width for g in groups) / (f * count)
    grid = sum(len(g.slots) * g.rows * g.width for g in groups) / (n * f * count)
    return (rows - 1) ** 2 + (width - 1) ** 2 + 0.3 * (grid - 1) ** 2


def partition(w, classification, groups):
    """Bound the table-clock jump after selection without redrawing any shapes."""
    start = w.first - campaign.REHEARSAL
    if classification or w.stage != "A" or start >= 730_000:
        yield from groups
        return
    limit = 32 if start < 250_000 else 64 if start < 490_000 else 128
    for g in groups:
        n = len(g.slots)
        pieces = (n + limit - 1) // limit
        # Balance each split to avoid a single tiny remainder.
        for i in range(pieces):
            slots = g.slots[i * n // pieces : (i + 1) * n // pieces]
            yield variable.Group(g.rows, g.width, slots)


def _generate(case, *, select):
    w = next(w for w in windows() if w.seed == case.seed)
    if (case.count, case.stage, case.offset) != (
        w.count,
        w.stage,
        campaign.window_start(w.first, w.count),
    ):
        raise ValueError("changed rising window")
    target = goal(w)
    p = size_law.heights(case.recipe, demand.STAGES["ABC".index(case.stage)])
    q = size_law.widths(case.recipe)
    n_cdf = variable._cdf(tilt(p, target[0]))
    f_cdf = variable._cdf(tilt(q, target[1]))
    role = case.role
    out = []
    picks = []
    for head in (False, True):
        slots = [i for i in range(w.count) if bool(role(i)[1]) == head]

        def proposal(seed, slots=slots, head=head):
            rng = np.random.default_rng([w.seed, int(head), seed])
            return _groups(slots.copy(), n_cdf, f_cdf, rng)

        if select:
            choices = [(proposal(i), i) for i in range(8)]
            groups, pick = min(choices, key=lambda v: discrepancy(v[0], target))
        else:
            pick = int(PICKS[2 * w.index + int(head)])
            groups = proposal(pick)
        picks.append(str(pick))
        out.extend(partition(w, head, groups))
    np.random.default_rng([w.seed, 2]).shuffle(out)
    return tuple(out), "".join(picks)


@lru_cache(maxsize=96)
def _scheduled(c):
    if len(PICKS) != 2 * sum(map(len, LENGTHS.values())):
        raise ValueError("unlocked shape proposals")
    return _generate(c, select=False)[0]


def selection():
    return "".join(_generate(case(w), select=True)[1] for w in windows())


@dataclass(frozen=True)
class Early(medium.Early):
    def series(self):
        return list(_scheduled(self))


@dataclass(frozen=True)
class Late(medium.Late):
    def series(self):
        return list(_scheduled(self))


def case(w, cores=64):
    if not 8 <= cores <= 64:
        raise ValueError("invalid core count")
    source = w.case(**POLICY)
    fields = dict(
        asdict(source), arm=VERSION, pages=64, workers=cores - (3 if w.stage == "A" else 4)
    )
    return Early(**fields) if w.stage == "A" else Late(**fields)
