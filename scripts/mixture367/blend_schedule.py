"""Verify matched substitutions on the balanced graph schedule before training."""

from collections import Counter

VERSIONS = {
    "blend": "matched-equal-367-v1",
    "more": "matched-native-367-v1",
    "pair": "matched-history-nine-367-v1",
}
TASKS = ("binary", "multiclass", "regression")
SOURCES = {"H": "history", "T": "nine-wide", "N": "native", "E": "equal-weight"}
COMMON = ("fresh", "supplement", "rare")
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


def check(rows, version, seen):
    from .typed_schedule import KEYS, addresses, check_keys, class_count

    if version not in VERSIONS.values():
        raise ValueError("unexpected matched training version")
    column = list(VERSIONS.values()).index(version)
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
            or role not in COUNTS
            or row["origin"] not in (COMMON if role == "common" else (SOURCES[role[column]],))
            or (row["origin"] == "rare" and kind != 0)
        ):
            raise ValueError("unexpected matched task, slot or source")
        check_keys(row, seen)
        actual[role, kind] += 1
    expected = {(r, k): n for r, group in COUNTS.items() for k, n in enumerate(group)}
    if actual != expected:
        raise ValueError("incorrect matched source quota")
