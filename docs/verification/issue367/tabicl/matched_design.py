"""Construct three exact substitutions and a disjoint grid of synthetic search recipes."""

import math
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from matched_supply import Option
from matched_table import sha
from mixture367 import blend_schedule as blend
from mixture367 import typed_schedule as typed
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

MATCHED = ("blend", "more", "pair")
# Targets are counts with a declared categorical predictor per binary, per K and regression.
TYPED = {
    "ENT": (28, 12, 140),
    "EET": (7, 2, 24),
    "NNH": (64, 66, 526),
    "HHH": (51, 52, 415),
    "TTT": (51, 56, 493),
}
CLASSES = (2, *range(3, 11), 0)


def fixed_counts():
    total = Counter(typed.class_count(n) for n in typed.addresses())
    result = Counter()
    offset = 0
    for role, (binary, multi, regression) in blend.COUNTS.items():
        if role == "common":
            continue
        result[role, 2] = binary
        result[role, 0] = regression
        for i in range(8):
            result[role, 3 + (offset + i) % 8] = multi // 8 + int(i < multi % 8)
        offset += multi % 8
    for k in CLASSES:
        result["common", k] = total[k] - sum(result[r, k] for r in TYPED)
    return result


def jitter(key):
    return int(sha(b"priority-367-v1" + bytes.fromhex(key))[:8], 16) / 2**32


def reduction(item):
    value = item.quality["reduction"]
    return -0.5 if value is None else min(1, max(-0.5, value))


def cost(item: Option, broad=False, hard=False):
    """Prefer repeatable learnability. Retain moderate and hard examples at all settings."""
    v = reduction(item)
    q = item.quality
    loss = (
        6 * (q["simple"] or item.low_levels)
        + 2 * (item.k == 2 and item.obs["minority"] < 32)
        + 0.8 * (not q["both_useful"])
        + 0.7 * (not 0.02 <= v <= 0.98)
        + 0.35 * abs(v - (0.25 if hard else 0.5))
        + jitter(item.key)
    )
    if hard:
        loss -= 0.9 * q["both_hard"] + 0.35 * (0.02 <= v < 0.25)
    extra = item.arm in ("rare", "supplement", "wide")
    edge = item.width <= 4 or item.width > 64
    return loss - (1.3 if broad else 0.20) * edge - 0.55 * extra - 0.15 * item.typed


def coordinates(rows):
    return np.array(
        [
            [
                math.log2(item.width),
                item.obs["categorical"] / item.width * 4,
                5 * reduction(item),
                8 * (item.obs["minority"] or 0) / 3072,
                8 * item.obs["features"]["missing"],
            ]
            for item in rows
        ]
    )


def match(targets, pool):
    if len(pool) < len(targets):
        raise ValueError("insufficient partner capacity")
    if not targets:
        return []
    distances = cdist(coordinates(targets), coordinates(pool), "cityblock")
    distances += np.asarray([cost(item) for item in pool])[None, :]
    order, selected = linear_sum_assignment(distances)
    if list(order) != list(range(len(targets))):
        raise ValueError("incomplete matched allocation")
    return [pool[i] for i in selected]


def take(rows, n, broad=False, hard=False):
    if not 0 <= n <= len(rows):
        raise ValueError(f"insufficient source capacity for {n} of {len(rows)}")
    return sorted(rows, key=lambda x: (cost(x, broad, hard), x.key))[:n]


def take_common(rows, n, rare, broad, hard):
    if not rows or rows[0].k != 2:
        return take(rows, n, broad, hard)
    low = take([item for item in rows if item.imbalanced], rare, broad, hard)
    rest = take([item for item in rows if not item.imbalanced], n - rare, broad, hard)
    return low + rest


def split_sources(sources):
    groups = defaultdict(list)
    for source in sources:
        item = source.base
        name = "common" if item.origin in blend.COMMON else item.origin
        groups[name, item.k].append(source)
    return groups


def matches(groups, k, counts):
    occupied = set()
    for role, targets in TYPED.items():
        letters = list(dict.fromkeys(role))
        pools = {}
        for letter in letters:
            group = groups[blend.SOURCES[letter], k]
            eligible = [r for r in group if r.base.key not in occupied]
            pools[letter] = [r.choose(18 if len(letters) == 1 else 0) for r in eligible]
        n = counts[role, k]
        low = max(0, *(n - sum(not r.typed for r in pool) for pool in pools.values()))
        high = min(n, *(sum(r.typed for r in pool) for pool in pools.values()))
        if low > high:
            raise ValueError(f"insufficient categorical matching capacity for {role} at K={k}")
        amount = max(low, min(high, targets[0 if k == 2 else 1 if k else 2]))
        for cat, size in ((True, amount), (False, n - amount)):
            chosen = {}
            for letter, rows in pools.items():
                group = [r for r in rows if r.typed == cat]
                if letter == letters[0]:
                    chosen[letter] = take(group, size, broad=len(letters) == 1)
                else:
                    chosen[letter] = match(chosen[letters[0]], group)
                occupied.update(r.key for r in chosen[letter])
            for i in range(size):
                yield role, tuple(chosen[letter][i] for letter in role)


def place(choices, slots):
    """Reuse the original graph positions. Randomize all remaining positions within K."""
    positions = {}
    free = defaultdict(list)
    needed = defaultdict(list)
    seen = set()
    for role, options in choices:
        items = {x.key for x in options}
        if seen & items:
            raise ValueError("repeated physical table")
        seen.update(items)
        first = options[0]
        if any(v.k != first.k or v.typed != first.typed for v in options):
            raise ValueError("unmatched class or categorical status")
        slot = first.slot
        if slot is None:
            needed[first.k].append((role, options))
        else:
            if slot in positions or typed.class_count(slot) != first.k:
                raise ValueError("unexpected physical class assignment")
            positions[slot] = (role, options)
    for slot in slots:
        if slot not in positions:
            free[typed.class_count(slot)].append(slot)
    for k in CLASSES:
        if len(free[k]) != len(needed[k]):
            raise ValueError("unfilled class positions")
        np.random.default_rng([36780, k]).shuffle(free[k])
        positions.update(zip(free[k], needed[k], strict=True))
    if set(positions) != set(slots):
        raise ValueError("unknown class slot")
    return positions


def placed(choices, names):
    slots = typed.addresses()
    assigned = place(choices, slots)
    result = {}
    for j, name in enumerate(names):
        rows = [(assigned[s][0], assigned[s][1][j]) for s in slots]
        version = blend.VERSIONS[name]
        index = [item.index(s, role, version) for s, (role, item) in zip(slots, rows, strict=True)]
        blend.check(index, version, set())
        result[name] = (index, [item for _, item in rows])
    return result


def fixed(groups):
    counts = fixed_counts()
    choices = []
    for k in CLASSES:
        common = [r.choose(18) for r in groups["common", k]]
        shared = take_common(common, counts["common", k], 1590, True, False)
        choices.extend(("common", (x, x, x)) for x in shared)
        choices.extend(matches(groups, k, counts))
    return placed(choices, MATCHED)


def policies():
    factors = product(blend.GRAPHS, blend.RATIOS, (False, True), (False, True), (6, 28))
    for graphs, ratio, broad, hard, percent in factors:
        key = f"g{graphs // 100}-{ratio}-b{int(broad)}-h{int(hard)}-m{percent}"
        yield key, dict(graphs=graphs, ratio=ratio, broad=broad, hard=hard, percent=percent)


def searched(groups, graphs, ratio, broad, hard, percent):
    quotas = blend.grid_counts(graphs, ratio)
    choices = []
    for key, n in quotas.items():
        name, k = key
        candidates = [r.choose(percent) for r in groups[key]]
        if name == "common":
            draw = take_common(candidates, n, 1680 if broad else 1360, broad, hard)
        else:
            draw = take(candidates, n, broad, hard)
        choices.extend(("search", (item,)) for item in draw)
    return placed(choices, ("search",))["search"]
