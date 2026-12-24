"""Direct a bounded part of the existing nomination allowance to verified loss peaks."""

from bisect import bisect_left
from collections import Counter

import numpy as np

from . import adaptive

VERSION = "synthetic-loss-strata-v1"
ROWS = (256, 512, 1024, 2048, 4096, 10000, 25000, 60000)
COLS = (16, 32, 64, 128, 256, 512)
GROUPS = ("native", "history", "nine-wide", "typed")
CELLS = len(ROWS) * len(COLS)


def cell(n, f):
    if not 1 <= n <= ROWS[-1] or not 1 <= f <= COLS[-1]:
        raise ValueError("outside measured shape range")
    return bisect_left(ROWS, n) * len(COLS) + bisect_left(COLS, f)


def study(through, checkpoint, evidence):
    return dict(
        version=VERSION,
        through=through,
        checkpoint=checkpoint,
        study=evidence,
        cells=[[0] * CELLS for _ in range(2)],
        families=[[0] * len(GROUPS) for _ in range(3)],
    )


def _matrix(values, m, n):
    return (
        type(values) is list
        and len(values) == m
        and all(
            type(row) is list
            and len(row) == n
            and all(type(x) is int and 0 <= x <= 255 for x in row)
            for row in values
        )
    )


def validate(spec):
    p = spec["pressure"]
    if (
        type(p) is not dict
        or set(p) != {"version", "through", "checkpoint", "study", "cells", "families"}
        or p["version"] != VERSION
        or type(p["through"]) is not int
        or p["through"] != spec["through"]
        or p["checkpoint"] != spec["checkpoint"]
        or type(p["study"]) is not str
        or len(p["study"]) != 64
        or set(p["study"]) - set("0123456789abcdef")
        or not _matrix(p["cells"], 2, CELLS)
        or not _matrix(p["families"], 3, len(GROUPS))
    ):
        raise ValueError("invalid loss priorities")


def augment(packet, base, priorities):
    adaptive.require(packet, base)
    if "pressure" in base:
        raise ValueError("already augmented")
    spec = {k: v for k, v in base.items() if k != "sha256"}
    spec["pressure"] = priorities
    spec["sha256"] = adaptive._digest(spec)
    adaptive.require(packet, spec)
    return spec


def units(n, f):
    """Bound the search effort in units of one modest task, without resizing a slot."""
    return max(1.0, n / 640, n * f / 24576)


def _candidates(case, groups, p):
    from .adaptive_draws import eligible

    ordinary = []
    pool = []
    for gid, g in enumerate(groups):
        cost = units(g.rows, g.width)
        small = eligible(case.stage, g.rows, g.width)
        i = cell(g.rows, g.width)
        for s in g.slots:
            role, k, _ = case.role(s)
            if role == "equal":
                continue
            if small:
                ordinary.append(s)
            shape = p["cells"][int(bool(k))][i]
            family = p["families"][adaptive.head(k)][GROUPS.index(role)]
            if shape or (family and small):
                # Task, class, source, balance and dimensions are fixed before this draw.
                weight = shape + (family / 2 if small else 0) + shape * family / 255
                pool.append((s, gid, (bool(k), i), cost, weight))
    return ordinary, pool


def _direct(rng, groups, pool, allowance):
    """Weighted sampling without replacement, with sparse cells and search cost in mind."""
    if not pool or not allowance:
        return frozenset()
    size = Counter(record[2] for record in pool)
    scale = np.array([w / (size[k] * cost) ** 0.5 for _, _, k, cost, w in pool])
    indices = np.argsort(rng.exponential(size=len(pool)) / scale, kind="stable")
    selected = set()
    counts = Counter()
    budget = 2 * allowance
    for pos in indices:
        slot, gid, _, units_required, _ = pool[pos]
        if units_required > budget or counts[gid] >= (len(groups[gid].slots) + 4) // 5:
            continue
        selected.add(slot)
        budget -= units_required
        counts[gid] += 1
        if len(selected) == allowance:
            break
    return frozenset(selected)


def nominate(case, groups, p):
    """Keep four fifths of the allowance on the original sampler when available."""
    rng = np.random.default_rng([45071, case.seed, 2])
    allowance = 15 * (case.count // 200)
    bank, pool = _candidates(case, groups, p)
    directed = _direct(rng, groups, pool, allowance // 5)
    free = [s for s in bank if s not in directed]
    n = min(len(free), allowance - len(directed))
    standard = frozenset(map(int, rng.choice(free, size=n, replace=False)))
    return standard | directed, directed
