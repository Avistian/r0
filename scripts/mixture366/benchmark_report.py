"""Recompute paired gains and strict coverage decisions from aggregate hit counts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_sources import ROOT, csv_rows, declarations, verify

CACHED_PACK = "6f38f8294f3e4ae3d0b4f058de0454142959fec90fbea79dd8251f04d72b00ba"
CACHED_HITS = "13db8a88c4507f34b876acb9bc769d57044974a45155d47269d8db7deba905ba"
POOLS = "12f9206f8bafb95c9ffb05345e3b9e9a7ae641df4085455e8671f58d331bcf5f"
ARMS = ("native", "primary", "nine", "history", "candidate6")
SEEDS = [(j, 37200 + 20 * j + d) for j in range(48, 64) for d in (0, 10)]


def verdict(total, measured, gain):
    return "PASS" if total == measured and measured > 0 and gain > 0 else "HOLD"


def deltas(paired):
    blocks = paired.mean(axis=1)
    draws = np.random.default_rng(38471).integers(0, 16, size=(20000, 16))
    lo, hi = np.quantile(blocks[draws].mean(axis=1), [0.025, 0.975])
    return float(blocks.mean()), float(lo), float(hi), int(sum(blocks > 1e-8))


def validate(rows, inventory):
    ids = {r["dataset"]: r["task"] for r in inventory if r["status"] == "MEASURED"}
    expected = {(j, s, i) for j, s in SEEDS for i in ids}
    counts = {}
    verify(ROOT / "pools.csv", POOLS)
    sizes = {int(r["seed"]): r for r in csv_rows(ROOT / "pools.csv")}
    for row in rows:
        key = j, seed, did = tuple(int(row[k]) for k in ("block", "seed", "dataset"))
        if key not in expected or key in counts:
            raise ValueError("unknown or repeated hit row")
        size = int(row["matched"])
        if size != int(sizes[seed][ids[did]]):
            raise ValueError("inconsistent support sizes")
        counts[key] = [int(row[k]) for k in ARMS]
        if any(v not in range(101) for v in counts[key]):
            raise ValueError("invalid hit count")
    if set(counts) != expected:
        raise ValueError("incomplete matched panel")
    return counts


def summary(scope, counts):
    state = Counter(r["status"] for r in scope)
    ids = [r["dataset"] for r in scope if r["status"] == "MEASURED"]
    n = len(ids)
    eligible = n + state["MISSING"] + state["NO_CONTEXT"]
    result = dict(
        total=len(scope),
        eligible=eligible,
        excluded=state["EXCLUDED"],
        short=state["SHORT"],
        missing=state["MISSING"],
        no_context=state["NO_CONTEXT"],
        measured=n,
        profiles={},
    )
    if not n:
        return result
    hits = np.asarray([[counts[j, s, i] for i in ids] for j, s in SEEDS])
    totals = hits.reshape(16, 2, n, len(ARMS)).sum(axis=2)
    for k, name in enumerate(ARMS):
        record = dict(mean=float(totals[:, :, k].mean() / 100))
        if k:
            diff = totals[:, :, k] - totals[:, :, 0]
            _, lo, hi, wins = deltas(diff / 100)
            delta = float(diff.mean() / 100)
            record.update(
                gain=delta,
                lower=lo,
                upper=hi,
                wins=wins,
                eligible=verdict(eligible, n, delta),
                full=verdict(len(scope), n, delta),
            )
        result["profiles"][name] = record
    return result


def report(folder, pin):
    inventory, _ = declarations(folder / "manifest.csv", pin)
    for row, observed in zip(inventory, csv_rows(folder / "availability.csv"), strict=True):
        if row["status"] == "SUPPLIED" and observed["status"] in {"MEASURED", "NO_CONTEXT"}:
            row["status"] = observed["status"]
        if observed != {k: str(v) for k, v in row.items()}:
            raise ValueError("inconsistent benchmark availability")
    counts = validate(csv_rows(folder / "hits.csv"), inventory)
    groups = {}
    for suite, task in (
        ("CC18", None),
        ("TabArena", None),
        ("TabArena", "classification"),
        ("TabArena", "regression"),
    ):
        scope = [
            r for r in inventory if r["suite"] == suite and (task is None or r["task"] == task)
        ]
        groups[suite if task is None else f"{suite}-{task}"] = summary(scope, counts)
    decision = {}
    for name in ARMS[1:]:
        decision[name] = {}
        for key in ("eligible", "full"):
            passed = all(
                groups[suite]["profiles"].get(name, {}).get(key) == "PASS"
                for suite in ("CC18", "TabArena")
            )
            decision[name][key] = "PASS" if passed else "HOLD"
    return dict(manifest=pin, decision=decision, groups=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT)
    p.add_argument("--pin", default=CACHED_PACK)
    p.add_argument("--hits", default=CACHED_HITS)
    args = p.parse_args()
    verify(args.folder / "hits.csv", args.hits)
    if csv_rows(args.folder / "hits.csv"):
        verify(args.folder / "pools.csv", POOLS)
    print(
        json.dumps(
            report(args.folder, args.pin),
            indent=2,
            allow_nan=False,
        )
    )
