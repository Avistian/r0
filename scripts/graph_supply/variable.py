"""Width-aware inventory with a table-weighted distribution of true shapes."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from . import campaign, plan, reuse, size_law, strata, uniqueness

VERSION = "graph-supply-variable-4096-v2"


@dataclass(frozen=True)
class Group:
    rows: int
    width: int
    slots: tuple[int, ...]


def capacity(n, f):
    """Bound observed activation pressure from row tokens, cells and inducing states."""
    if type(n) is not int or type(f) is not int or not 64 <= n <= 4096 or not 1 <= f <= 512:
        raise ValueError("invalid microbatch size")
    return max(1, min(256, 41000 // n, 1_670_000 // (n * f), 11200 // f))


def calibrated_capacity(n, f):
    """The resident VRAM law with 2 GiB protection for optimizer, copies and fragmentation."""
    from . import step_schedule

    if type(n) is not int or type(f) is not int or not 64 <= n <= 4096 or not 1 <= f <= 512:
        raise ValueError("outside Stage A shape envelope")
    return step_schedule.resident_capacity(n, f)


def _cdf(probabilities):
    """Match Generator.choice(p=...) once for all draws, including zero-mass tails."""
    values = probabilities.cumsum()
    values /= values[-1]
    return values.tolist()


def _shapes(recipe, rng, size, cap):
    # A random table should see p(n,f). A group of b carries b tables,
    # so sample subsequent groups proportional to p(n,f) / b. Start at a
    # random position in a size-biased group for an unbiased finite prefix.
    p = _cdf(size_law.heights(recipe, cap))
    q = _cdf(size_law.widths(recipe))
    yield from sample_shapes(p, q, rng, size)


def sample_shapes(p, q, rng, size):
    """Draw size-corrected groups from the two table-weighted CDFs."""
    n = bisect_right(p, rng.random())
    f = bisect_right(q, rng.random())
    yield n, f, int(rng.integers(1, size(n, f) + 1))
    while True:
        n = bisect_right(p, rng.random())
        f = bisect_right(q, rng.random())
        batch = size(n, f)
        if rng.random() * batch < 1:
            yield n, f, batch


def series(recipe, count, seed, *, calibrated=False):
    size = calibrated_capacity if calibrated else capacity
    return grouped(recipe, count, seed, 4096, strata.role, size)


def grouped(recipe, count, seed, cap, role, size):
    strata.quotas(count)
    rng = np.random.default_rng([367912, seed] if cap == 4096 else [367912, seed, cap])
    groups = []
    for head in (False, True):
        slots = [i for i in range(count) if bool(role(i)[1]) == head]
        rng.shuffle(slots)
        first = 0
        for n, f, batch in _shapes(recipe, rng, size, cap):
            groups.append(Group(n, f, tuple(slots[first : first + batch])))
            first += batch
            if first >= len(slots):
                break
    rng.shuffle(groups)
    return groups


MAX_BUNDLE = 16


def bundles(group, *, role=strata.role, size=reuse.DRAWS):
    """Keep the original output positions. Use a fresh graph for other roles."""
    if type(size) is not int or not 1 <= size <= MAX_BUNDLE:
        raise ValueError("invalid worker assignment size")
    pools = {"rare": [], "other": []}
    for slot in group.slots:
        tag = role(slot)[2]
        if tag:
            pools[tag].append(slot)
        else:
            yield Group(group.rows, group.width, (slot,))
    for pool in pools.values():
        pool.sort()
        for start in range(0, len(pool), size):
            yield Group(group.rows, group.width, tuple(pool[start : start + size]))


# Preserve every address and refusal from v1. Additional passes through the
# inventory allocate disjoint counters to the same (slot, shape, role).
PAGE_ATTEMPTS = 128
LIMIT = PAGE_ATTEMPTS * 16


def _legacy(slot, count, offset, attempt, group):
    if (
        not 0 <= slot < count
        or not 0 <= attempt < LIMIT
        or offset < 0
        or offset + count * (PAGE_ATTEMPTS + 1) * (LIMIT // PAGE_ATTEMPTS) >= 1_000_000_000
    ):
        raise ValueError("invalid variable proposal range")
    # The stride rotates schema quarters on each refusal. Independent
    # counters leave a slot's addresses unchanged across producer counts.
    page, index = divmod(attempt, PAGE_ATTEMPTS)
    address = offset + (slot + page * count) * (PAGE_ATTEMPTS + 1) + index
    if group != "equal":
        address += 10**9
    return address


def issue(slot, rows, count, offset, attempt, previous, *, role=strata.role, overflow=None):
    group, classes, balance = role(slot)
    if offset >= campaign.FIRST:
        address = campaign.address(offset, count, slot, attempt, overflow)
    else:
        address = _legacy(slot, count, offset, attempt, group)
    job = plan.Job(slot, group, classes, rows, address)
    if not balance:
        if previous:
            raise ValueError("non-binary continuation")
        return job
    fresh = plan.Match(**vars(job), balance=balance, eligible=balance)
    if previous is None:
        return fresh
    if previous["balance"] != balance:
        raise ValueError("incompatible reuse stratum")
    origin = previous.get("origin", previous["address"])
    # The next slot starts on page zero even after a late success.
    # Do not let a later allocation become a parent of an earlier one.
    if origin >= address or previous.get("part", 0) + 1 >= reuse.DRAWS:
        return fresh
    return plan.Sibling(
        **vars(fresh),
        origin=origin,
        part=previous.get("part", 0) + 1,
    )


def make(
    bundle,
    *,
    count,
    offset,
    emit,
    role=strata.role,
    overflow=None,
    observe=False,
    split=False,
    screened=False,
    claim=None,
    focus=None,
):
    # A worker may keep a longer assignment when a refusal leaves unused
    # draws at the end of a block. Each distinct fit still emits at most four.
    if not 1 <= len(bundle.slots) <= MAX_BUNDLE:
        raise ValueError("invalid graph draw count")
    if len(bundle.slots) > 1:
        kind, classes, tag = role(bundle.slots[0])
        if (
            kind != "typed"
            or classes != 2
            or not tag
            or any(role(i) != (kind, classes, tag) for i in bundle.slots)
            or any(a >= b for a, b in pairwise(bundle.slots))
        ):
            raise ValueError("incompatible binary work assignment")
    if screened and not observe:
        raise ValueError("support screen requires the masked recipe")
    produce = reuse.Producer(observe=True, screened=screened) if observe else reuse.Producer()
    results = []
    previous = None
    try:
        for slot in bundle.slots:
            target = focus is not None and slot in focus.targets
            redraws = 0
            for attempt in range(LIMIT):
                job = issue(
                    slot,
                    bundle.rows,
                    count,
                    offset,
                    attempt,
                    previous,
                    role=role,
                    overflow=overflow,
                )
                example, record = produce(job, width=bundle.width)
                if target and example is not None:
                    example, record = focus.admit(example, record, redraws)
                    redraws += int(example is None)
                example, record = uniqueness.screen(example, record, claim)
                emit(dict(attempt=attempt, **record))
                if example is not None:
                    results.append(example)
                    # Do not let a selected fit bias an ordinary sister draw.
                    previous = None if target else record
                    break
                previous = None
            else:
                raise RuntimeError(f"exhausted {LIMIT} proposals for slot {slot}")
            # After an overflow the next slot cannot reuse this fit. The
            # supervisor already gave it to a free worker at the first grant.
            if split and offset >= campaign.FIRST and attempt >= campaign.ATTEMPTS:
                break
        return results
    finally:
        produce.close()


def assign(groups):
    """Match roles to the same shape histogram before observing any table.

    The strictest eligibility sets nest inside all subsequent sets. Uniform
    drawing without replacement at each cut avoids privileging early slots.
    The price is an explicit dependence between task type and table size.
    """
    from collections import defaultdict

    bins = defaultdict(list)
    positions = []
    for group in groups:
        for slot in group.slots:
            role, k, _ = strata.role(slot)
            restricted = role in ("typed", "equal")
            minimum = max(128, 32 * k) if restricted else 12 * k if role == "native" else 0
            bins[bool(k), restricted, minimum].append(slot)
            positions.append((bool(k), group.rows, group.width))
    if not positions:
        raise ValueError("empty shape inventory")
    rng = np.random.default_rng([367912, positions[0][1], groups[0].slots[0]])
    head, rows, width = np.asarray(positions).T
    output = np.full(len(rows), -1)
    for (cls, restricted, minimum), slots in sorted(bins.items(), reverse=True):
        ok = (output < 0) & (head == cls) & (rows >= minimum)
        if restricted:
            ok &= 2 * width <= rows
        candidates = np.flatnonzero(ok)
        if len(candidates) < len(slots):
            raise ValueError(f"no eligible shape for {len(slots) - len(candidates)} slots")
        output[rng.choice(candidates, len(slots), replace=False)] = slots
    start = 0
    result = []
    for g in groups:
        stop = start + len(g.slots)
        result.append(Group(g.rows, g.width, tuple(map(int, output[start:stop]))))
        start = stop
    return result
