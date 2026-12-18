"""Verify matched substitutions on the balanced graph schedule before training."""

from collections import Counter

VERSIONS = {
    "blend": "matched-equal-367-v1",
    "more": "matched-native-367-v1",
    "pair": "matched-history-nine-367-v1",
    "search": "search-367-v1",
}
TASKS = ("binary", "multiclass", "regression")
SOURCES = {"H": "history", "T": "nine-wide", "N": "native", "E": "equal-weight"}
COMMON = ("fresh", "supplement", "rare")
GRAPHS = (3500, 5000, 6500)
# Within each remaining class count, use History, Nine-wide, Native, Equal-weight.
RATIOS = {
    "native": (30, 30, 30, 10),
    "history": (36, 36, 8, 20),
    "equal": (22, 22, 22, 34),
}
# Each letter in a row identifies one source in the three conditions, in order.
# A repeated letter uses the same physical table in the same position.
COUNTS = {
    "common": (3034, 983, 983),
    "HHH": (75, 588, 587),
    "TTT": (75, 587, 588),
    "NNH": (75, 588, 587),
    "ENT": (60, 470, 470),
    "EET": (15, 117, 118),
}


def apportion(total, weights):
    """Keep the exact number of positions by assigning largest remainders first."""
    denominator = sum(weights)
    if total < 0 or min(weights) < 0 or not denominator:
        raise ValueError("unexpected source shares")
    counts = [total * v // denominator for v in weights]
    residues = [total * v % denominator for v in weights]
    order = sorted(range(len(counts)), key=lambda i: -residues[i])
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def grid_counts(graphs, ratio):
    from .typed_schedule import addresses, class_count

    if graphs not in GRAPHS or ratio not in RATIOS:
        raise ValueError("unknown source policy")
    total = Counter(class_count(slot) for slot in addresses())
    common = {2: 2950, 0: (graphs - 2950) // 2}
    classes = range(3, 11)
    shared = apportion(graphs - sum(common.values()), [total[k] for k in classes])
    common.update(zip(classes, shared, strict=True))
    result = Counter()
    for k, count in common.items():
        result["common", k] = count
        sizes = apportion(total[k] - count, RATIOS[ratio])
        for arm, n in zip(SOURCES.values(), sizes, strict=True):
            result[arm, k] = n
    return result


def valid_role(role, origin, column, search):
    if search:
        return role == "search" and origin in (*COMMON, *SOURCES.values())
    if role not in COUNTS:
        return False
    return origin in COMMON if role == "common" else origin == SOURCES[role[column]]


def check(rows, version, seen):
    from .typed_schedule import KEYS, addresses, check_keys, class_count

    if version not in VERSIONS.values():
        raise ValueError("unexpected matched training version")
    column = list(VERSIONS.values()).index(version)
    search = version == VERSIONS["search"]
    actual = Counter()
    for slot, row in zip(addresses(), rows, strict=True):
        role = row.get("role")
        kind = slot % 3
        meta = dict(
            slot=slot,
            vocabulary="declared",
            task_type=TASKS[kind],
            classes=class_count(slot),
            blend=version,
        )
        if (
            set(row) != {*KEYS, *meta, "active", "origin", "role"}
            or any(type(row[k]) is not type(v) or row[k] != v for k, v in meta.items())
            or type(row["active"]) is not int
            or not 2 <= row["active"] <= 256
            or not isinstance(role, str)
            or not valid_role(role, row["origin"], column, search)
            or (row["origin"] == "rare" and kind != 0)
        ):
            raise ValueError("unexpected matched task, slot or source")
        check_keys(row, seen)
        if search:
            origin = "common" if row["origin"] in COMMON else row["origin"]
            actual[origin, row["classes"]] += 1
        else:
            actual[role, kind] += 1
    if search:
        if not any(actual == grid_counts(n, p) for n in GRAPHS for p in RATIOS):
            raise ValueError("incorrect search source quota")
        return
    expected = {(r, k): n for r, group in COUNTS.items() for k, n in enumerate(group)}
    if actual != expected:
        raise ValueError("incorrect matched source quota")
