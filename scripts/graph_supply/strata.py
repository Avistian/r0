"""Streaming version of the 51 source, class and binary balance cells at full width."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .graph import Refused

VERSION = "graph-supply-stratified-4096-v1"
MATCHED_VERSION = "graph-supply-stratified-4096-v2"

# From #426 context-catalog/scale-stock.csv. To realize exactly 13 of every
# 200 Equal-weight slots, move one History regression per 10,000 to Equal.
# The other 49 counts, including both binary strata, stay fixed.
_TYPED = {0: 275, 3: 34, 4: 35, 5: 35, 6: 34, 7: 35, 8: 34, 9: 34, 10: 34}
_COMMON = {0: 917, **{k: 115 for k in range(2, 11)}}
_PARTS = {
    "native": {0: 917, **{k: 114 + int(k in (2, 8, 10)) for k in range(2, 11)}},
    "history": _COMMON,
    "nine-wide": _COMMON,
    "equal": {0: 307, **{k: 38 + int(k == 2) for k in range(2, 11)}},
}


def _spread(counts):
    """Interleave a fixed inventory by the centers of its equally spaced slots."""
    schedule = [(Fraction(2 * i + 1, 2 * n), role) for role, n in counts.items() for i in range(n)]
    return iter(role for _, role in sorted(schedule))


@lru_cache(maxsize=1)
def _cycle():
    sources = _spread({"native": 1946, "history": 1952, "nine-wide": 1952})
    binary = _spread({"rare": 1680, "other": 1270})
    others = _spread(_TYPED)
    parts = {g: _spread(counts) for g, counts in _PARTS.items()}
    cycle = []
    for block in range(50):
        slots = [("typed", 2, next(binary)) for _ in range(59)]
        slots.extend(("typed", next(others), None) for _ in range(11))
        for _ in range(117):
            g = next(sources)
            slots.append((g, next(parts[g]), None))
        slots.extend(("equal", next(parts["equal"]), None) for _ in range(13))
        np.random.default_rng([36785, 51, block]).shuffle(slots)
        cycle.extend(slots)
    return tuple(cycle)


def role(slot):
    return _cycle()[slot % 10000]


def quotas(n):
    if type(n) is not int or n < 1 or n % 200:
        raise ValueError("stratified runs require whole blocks of 200")
    cycles, left = divmod(n, 10000)
    total = Counter(_cycle()[:left])
    if cycles:
        total.update({k: v * cycles for k, v in Counter(_cycle()).items()})
    return total


def bounds(context):
    """Scale both inclusive thresholds with labeled observations, requiring two examples."""
    if type(context) is not int or not 48 <= context <= 4096:
        raise ValueError("invalid binary fit size")
    return max(2, (32 * context + 3071) // 3072), 612 * context // 3072


def check(y, balance, *, context=3072):
    """Use only the labeled prefix, preserving both original inclusive boundaries."""
    if len(y) < context or balance not in ("rare", "other", "either"):
        raise ValueError("invalid binary balance request")
    lo, hi = bounds(context)
    counts = np.bincount(y[:context], minlength=2)
    if len(counts) != 2:
        raise ValueError("unexpected binary label")
    n = int(counts.min())
    if n < lo:
        raise Refused(f"minority below {lo}")
    if balance != "either" and (n <= hi) != (balance == "rare"):
        raise Refused(f"minority outside {balance} stratum")
    return n


class Matching:
    """One credit for each open ordinary binary slot in the scheduled prefix.

    Imbalanced draws are much rarer. A producer with an ordinary credit may
    also fill an imbalanced slot, returning that credit. This keeps many
    workers screening for the rarer tables without front-loading all the
    ordinary ones. The final delivery cap is always checked separately.
    """

    def __init__(self):
        self.open = 0

    def request(self, balance, *, fresh, end, limits):
        if fresh and balance == "other":
            self.open += 1
        if limits is not None and not limits["typed", 2, "other"]:
            return "rare"
        if limits is not None and not limits["typed", 2, "rare"]:
            return "other"
        if self.open > 0:
            self.open -= 1
            return "either"
        return "either" if end else "rare"

    def resolve(self, row):
        if row.get("eligible") == "either" and (
            row["status"] != "accepted" or row["selected"] != "other"
        ):
            self.open += 1
