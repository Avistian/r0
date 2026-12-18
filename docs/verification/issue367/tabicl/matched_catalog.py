"""Audit the sealed 72-recipe ledger with a standard-library reader and retain exact rows."""

import argparse
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

WEIGHTS = {"shape": 0.35, "behavior": 0.20, "joint": 0.20, "shape_q10": 0.10, "breadth": 0.15}
PARTS = tuple(product((3500, 5000, 6500), ("native", "history", "equal")))
TASKS = {"binary", "multiclass", "regression"}
SHARES = ("fresh", "supplement", "rare", "wide")


def policies():
    for graphs, ratio in PARTS:
        for broad, hard, percent in product((False, True), (False, True), (6, 28)):
            key = f"g{graphs // 100}-{ratio}-b{int(broad)}-h{int(hard)}-m{percent}"
            yield key, dict(graphs=graphs, ratio=ratio, broad=broad, hard=hard, percent=percent)


def check(row):
    """Independently recompute the stated rule, including the binding task in each term."""
    counts = row["counts"]
    tasks = row["tasks"]
    if set(tasks) != TASKS or set(row["coverage"]) != {"classification", "regression"}:
        raise ValueError("unexpected tasks")
    if set(row["replacements"]) != {"blend", "more", "pair", "typed"}:
        raise ValueError("different control draws")
    minima = {"typed": 5000, "missing": 800, "narrow": 150, "wide": 200, "imbalanced": 1334}
    maxima = {"simple": 166, "two_levels": 33}
    why = [k for k, n in minima.items() if counts[k] < n]
    why.extend(k for k, n in maxima.items() if counts[k] > n)
    if any(v["useful"] < 1667 for v in tasks.values()):
        why.append("useful")
    if any(n < 1000 for n in row["replacements"].values()):
        why.append("near_duplicate")
    quantities = [counts[k] for k in minima] + [min(t["hard"] for t in tasks.values())]
    caps = (6500, 1800, 450, 800, 1667, 250)
    breadth = fmean(min(n / cap, 1.0) for n, cap in zip(quantities, caps, strict=True))
    terms = {}
    for key in WEIGHTS:
        if key == "breadth":
            terms[key] = breadth
            continue
        values = [t[key] for t in row["coverage"].values()]
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("coverage outside probability range")
        terms[key] = min(values)
    value = math.fsum(WEIGHTS[k] * terms[k] for k in WEIGHTS)
    if (
        row["violations"] != why
        or not math.isclose(breadth, row["breadth"], abs_tol=1e-14, rel_tol=0)
        or not math.isclose(value, row["score"], abs_tol=1e-14, rel_tol=0)
    ):
        raise ValueError("different rule for admission or scoring")
    return terms


def sensitivity(grid):
    """Explore alternative weights only after recording the original choice."""
    terms = {k: check(row) for k, row in grid.items()}
    ranked = sorted(
        (k for k in grid if not grid[k]["violations"]),
        key=lambda k: (-grid[k]["score"], k),
    )
    if not ranked:
        raise ValueError("no eligible recipes")

    def winner(weights):
        def score(key):
            return math.fsum(terms[key][k] * w for k, w in weights.items())

        return min(ranked, key=lambda k: (-score(k), k))

    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    omitted = {k: winner({i: w for i, w in WEIGHTS.items() if i != k}) for k in WEIGHTS}
    equal = winner(dict.fromkeys(WEIGHTS, 1 / len(WEIGHTS)))
    return dict(
        selected=best,
        runner_up=runner,
        eligible=len(ranked),
        margin=grid[best]["score"] - grid[runner]["score"] if runner else None,
        failures=dict(Counter(v for r in grid.values() for v in r["violations"])),
        omit=omitted,
        equal=equal,
    )


def checked_rows(raw):
    """Verify all 72 policy addresses, assignments and physical index digests."""
    grid = {}
    unique = set()
    for (name, policy), row in zip(policies(), map(json.loads, raw.splitlines()), strict=True):
        key = row["index_sha256"]
        amounts = row["pools"]
        if (
            row["key"] != name
            or row["policy"] != policy
            or sum(amounts.values()) != 10000
            or sum(amounts.get(k, 0) for k in SHARES) != policy["graphs"]
            or key in unique
            or len(bytes.fromhex(key)) != 32
        ):
            raise ValueError("unexpected recipe, order, index or table count")
        unique.add(key)
        grid[name] = row
    return grid


def unpack(seal, raw, expected):
    decision = json.loads(seal)
    search = decision["search"]
    if (
        hashlib.sha256(seal).hexdigest() != expected
        or hashlib.sha256(raw).hexdigest() != search["grid_sha256"]
    ):
        raise ValueError("wrong digest for recipe selection")
    grid = checked_rows(raw)
    summary = sensitivity(grid)
    selected = grid[summary["selected"]]
    if (
        decision["diagnostic_only"] is not True
        or len(grid) != search["evaluated"]
        or summary["eligible"] != search["eligible"]
        or selected != search["selected"]
        or selected["index_sha256"] != decision["populations"]["search"]["index_sha256"]
    ):
        raise ValueError("unexpected measured design")
    return dict(sha256=expected, decision=decision, rows=grid, sensitivity=summary)


def parts():
    return [f"graphs-{graphs}-{ratio}.jsonl" for graphs, ratio in PARTS]


def read_export(folder, expected):
    raw = b"".join((folder / p).read_bytes() for p in parts())
    return unpack((folder / "sealed.json").read_bytes(), raw, expected)


def export(source, expected, target):
    raw = (source / "grid.jsonl").read_bytes()
    seal = (source / "sealed.json").read_bytes()
    result = unpack(seal, raw, expected)
    target.mkdir()
    with (target / "sealed.json").open("xb") as f:
        f.write(seal)
    lines = raw.splitlines(keepends=True)
    for i, name in enumerate(parts()):
        with (target / name).open("xb") as f:
            f.writelines(lines[8 * i : 8 * (i + 1)])
    if read_export(target, expected) != result:
        raise ValueError("changed records on readback")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = export(args.source, args.seal, args.out)
    print(json.dumps(data["sensitivity"], indent=2))
