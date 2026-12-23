"""An explicit table count fixes every production window, role and shape seed."""

from dataclasses import asdict, dataclass
from functools import cached_property, lru_cache

import numpy as np
from graph_supply import campaign, curriculum, demand, measured_batches, size_law, strata, variable

TOTALS = (40_000_000, 45_000_000, 50_000_000)
PERCENT = (91, 7, 2)
PILOT = 10_000
EXACT = 200
VERSION = "pretrain-91-7-2-v1"
METERED = "metered-45m-v1"
POLICY = dict(recipe="C128M6", balanced=True, measured=True, screened=True)


def metered(packet):
    """Only this exact allocation has a measured-cost throughput exception."""
    if "policy" not in packet:
        return False
    campaign = packet["campaign"]
    if (
        packet["policy"] != METERED
        or packet["arm"] != "pretrain"
        or packet["cores"] != 64
        or campaign["total"] != 45_000_000
        or campaign["version"] != VERSION
    ):
        raise ValueError("unexpected metered campaign")
    return True


def allocation(total):
    if type(total) is not int or total not in TOTALS:
        raise ValueError("choose 40000000, 45000000 or 50000000 applied tables")
    return tuple(total * share // 100 for share in PERCENT)


def shape_seed(total):
    return 3_719_001 + 10_000 * TOTALS.index(total)


@lru_cache(maxsize=3, typed=True)
def select(total):
    return Layout(allocation(total), shape_seed(total))


# Endpoints apply to ordinary tables. Keep increasing even at the beginning
# of each stage, with much of the additional work in its last quarter.
KNOTS = ((512, 24), (1024, 30), (3072, 35), (15750, 44))


def target(stage, fraction):
    if stage not in ("A", "B", "C") or type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("invalid curriculum position")
    j = "ABC".index(stage)
    t = 0.1 * fraction + 0.9 * fraction**6
    return tuple(a + t * (b - a) for a, b in zip(KNOTS[j], KNOTS[j + 1], strict=True))


@dataclass(frozen=True)
class Layout(curriculum.Layout):
    """Use complete 10k source cycles in A and spread maximum shapes across C."""

    def __post_init__(self):
        if (
            not isinstance(self.counts, tuple)
            or any(type(n) is not int for n in self.counts)
            or self.counts != allocation(sum(self.counts))
            or type(self.seed) is not int
            or self.seed != shape_seed(sum(self.counts))
        ):
            raise ValueError("unapproved main training inventory")

    @cached_property
    def _index(self):
        items = {}
        first = 0
        for stage, count, size in zip("ABC", self.counts, (40000, 2400, 1200), strict=True):
            end = first + count
            while first < end:
                left = end - first
                n = PILOT if not first else min(left, size)
                i = len(items)
                items[first] = curriculum.Window(i, stage, first, n, self.seed + i)
                first += n
        return items

    def windows(self):
        return iter(self._index.values())

    def at(self, cursor):
        if type(cursor) is not int or cursor not in self._index:
            raise ValueError("expected exact start of a production window")
        return self._index[cursor]

    def goal(self, window):
        if self.at(window.first) != window:
            raise ValueError("different curriculum window")
        j = "ABC".index(window.stage)
        t = (window.first - sum(self.counts[:j]) + window.count / 2) / self.counts[j]
        return target(window.stage, t)

    @cached_property
    def _anchors(self):
        # 100 ordinary C windows between 5% and 95% of the table clock.
        # Rotate 67 classifier pairs, one mixed pair and 32 regression pairs.
        # This preserves the specialist ratio of a 200-slot graph-only block.
        c = [w for w in self.windows() if w.stage == "C"]
        result = {}
        for i in range(EXACT // 2):
            w = c[(100 + 9 * (2 * i + 1)) * len(c) // 2000]
            block = (37 * i) % 100
            result[w.index] = (block <= 67, block < 67)
        return result

    def anchors(self, window):
        return self._anchors.get(window.index, ())

    def case(self, window, cores=64):
        if type(cores) is not int or not 8 <= cores <= 64 or self.at(window.first) != window:
            raise ValueError("unexpected worker count or production window")
        early = window.stage == "A"
        fields = asdict(window.case(**POLICY))
        fields.update(total=sum(self.counts), workers=cores - (3 if early else 4))
        if early:
            return Early(**dict(fields, pages=96, prefill=2400))
        return Late(**dict(fields, pages=64))

    def expected_case(self, window, options):
        return self.case(window)


@dataclass(frozen=True, kw_only=True)
class Early(measured_batches.Screened):
    total: int

    def series(self):
        return list(groups(self))


@dataclass(frozen=True, kw_only=True)
class Late(measured_batches.Balanced):
    total: int

    def series(self):
        return list(groups(self))


def _limit(layout, w):
    if w.stage != "A":
        return None
    t = w.first / layout.counts[0]
    return 160 if t < 0.25 else 256 if t < 0.50 else 512 if t < 0.75 else None


@lru_cache(maxsize=12)
def groups(case):
    layout = select(case.total)
    first, extra = divmod(case.offset - campaign.FIRST, campaign.STRIDE)
    w = layout.at(first)
    if extra or (w.stage, w.count, w.seed) != (case.stage, case.count, case.seed):
        raise ValueError("wrong production window")
    mean_n, mean_f = layout.goal(w)
    cap = demand.STAGES["ABC".index(w.stage)]
    p = variable._cdf(size_law.tilt(size_law.heights(case.recipe, cap), mean_n))
    q = variable._cdf(size_law.tilt(size_law.widths(case.recipe), mean_f))
    limit = _limit(layout, w)
    role = case.role
    out = []
    for head in (False, True):
        slots = [i for i in range(w.count) if bool(role(i)[1]) == head]
        rng = np.random.default_rng([w.seed, int(head)])
        rng.shuffle(slots)
        count = layout.anchors(w).count(head)
        if count:
            out.append(variable.Group(60000, 512, tuple(slots[:count])))
        for n, f, b in variable.sample_shapes(p, q, rng, case.capacity):
            end = min(count + b, len(slots))
            # Split only after sampling so the cap never skews the table law.
            size = end - count
            pieces = 1 if limit is None else (size + limit - 1) // limit
            for k in range(pieces):
                a = count + k * size // pieces
                z = count + (k + 1) * size // pieces
                out.append(variable.Group(n, f, tuple(slots[a:z])))
            count = end
            if count == len(slots):
                break
    np.random.default_rng([w.seed, 2]).shuffle(out)
    return tuple(dispatch(out) if w.stage == "A" else out)


def dispatch(items):
    """Open wide Equal-weight searches early, without looking at any outcomes.

    Preserve the two initial pages, the order of ordinary groups and every
    slot assignment. The normal ready-first loader can overlap the searches.
    """
    work = [
        i
        for i, g in enumerate(items)
        if i >= 2 and g.width >= 96 and any(strata.role(k)[0] == "equal" for k in g.slots)
    ]
    first = sorted(work, key=lambda i: items[i].width, reverse=True)[:16]
    promoted = set(first)
    return [
        *items[:2],
        *(items[i] for i in first),
        *(items[i] for i in range(2, len(items)) if i not in promoted),
    ]
