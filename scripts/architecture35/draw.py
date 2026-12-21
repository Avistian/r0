"""Cross-check the aggregate replacement draw independently of the private cache builder."""

import hashlib
import json
from collections import Counter

from graph_supply import fixed_probe

from . import continuation as follow
from . import frozen

# Ordered public (family, number of classes, rare flag, slots) tuples from #367.
QUOTAS = "930809275e38254f3085af4a59df7622295b760e58532aae5ec75a4d653a0a55"


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def binary(rows, counts):
    """Each request ends with one acceptance or 128 unsuccessful attempts."""
    parts, requests = 11, 3008
    if len(rows) != parts or any(
        len({r[k] for r in rows}) != parts for k in ("source", "measured")
    ):
        raise ValueError("missing or duplicate binary partition")
    total = Counter()
    for i, record in enumerate(rows):
        slots = len(range(i, requests, parts))
        attempts = record["counts"]
        passed = attempts["accepted"]
        if (
            any(type(n) is not int or n < 0 for n in attempts.values())
            or passed > slots
            or not passed + 128 * (slots - passed) <= sum(attempts.values()) <= 128 * slots
        ):
            raise ValueError("inconsistent binary generation attempts")
        total.update(attempts)
    if dict(total) != counts:
        raise ValueError("unaccounted generation attempts")
    accepted = total["accepted"]
    return dict(
        requests=requests,
        accepted=accepted,
        exhausted=requests - accepted,
        attempts=total.total(),
        refused=total.total() - accepted,
    )


def content(record):
    """Exact table uniqueness allows a query to equal a feature vector in its own support."""
    for name, views in (("parent", 40000), ("new", 20000), ("validation", 96)):
        row = record[name]
        if (row["views"], row["queries"], row["unique"]) != (views, 256 * views, [views] * 3):
            raise ValueError("unmatched or repeated views")
        same = row["all_match"]
        if not (0 <= same <= views and 256 * same <= row["matches"] <= 255 * views + same):
            raise ValueError("inconsistent query matches")
    if record["fixed_probe"] != dict(unique=256, panel=fixed_probe.SEAL):
        raise ValueError("different fixed probe")
    return record["new"]["matches"] / record["new"]["queries"]


def quotas(record):
    cells = record["cells"]
    original = [row[:-1] for row in cells]
    if hashlib.sha256(encode(original)).hexdigest() != QUOTAS:
        raise ValueError("different frozen mixture")
    n = record["selected"]
    full = n == 10000
    proposal = record["full_draw"]
    failed = bool(proposal["shortfall"] or proposal.get("violations"))
    expected = {"2048": 10000} if full else {"2048": 28, "4096": 4986}
    if (
        full == failed
        or record["slots"] != 10000
        or n != sum(expected.values())
        or record["used_rows"] != expected
        or any(count != (slots if full else (slots + 1) // 2) for *_, slots, count in cells)
    ):
        raise ValueError("wrong number of physical problems or disjoint rows")
    groups = Counter()
    for family, _, _, slots, _ in cells:
        groups[family] += slots
    return dict(groups)


def verify(record):
    """Check all public counts and seals. Checking actual examples requires the private replay."""
    if (
        record["policy"] != [3500, "native", True, False, 6]
        or record["original"] != frozen.INDEX
        or record["manifest"] != follow.MANIFEST
        or record["data"] != follow.DATA
        or record["index"] != follow.INDEX
        or record["bytes"] != follow.SIZE
        or record["bytes"] != 4096 * (record["columns"] + follow.STEPS * frozen.BATCH)
        or record["schedules"] != {str(k): v for k, v in follow.SCHEDULES.items()}
    ):
        raise ValueError("different sealed follow-up data")
    report = record["replacements"]
    if (
        report["violations"]
        or sum(report["pools"].values()) != record["slots"]
        or report["replacements"]["parent"] != record["selected"]
        or min(report["replacements"].values()) < 1000
        or min(t["useful"] for t in report["tasks"].values()) < 1667
    ):
        raise ValueError("unqualified mixture replacement")
    groups = quotas(record)
    generated = binary(record["receipts"], record["attempts"])
    overlap = content(record["content"])
    if hashlib.sha256(encode(record)).hexdigest() != follow.DRAW:
        raise ValueError("different aggregate training receipt")
    return dict(slots=groups, binary=generated, matches_fraction=overlap)


def release(root, out):
    record = json.loads((root / "draw.json").read_bytes())
    verify(record)
    receipts = record.pop("receipts")
    for name, value in (("draw", record), ("draw-receipts", receipts)):
        with (out / f"{name}.json").open("xb") as file:
            file.write(encode(value) + b"\n")


def replay(folder):
    record = json.loads((folder / "draw.json").read_bytes())
    record["receipts"] = json.loads((folder / "draw-receipts.json").read_bytes())
    return verify(record)
