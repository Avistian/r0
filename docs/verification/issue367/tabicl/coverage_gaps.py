"""Separate equal-sample coverage, finite-population coverage and descriptor sensitivity."""

import argparse
import json
import sys
from pathlib import Path

import matched_coverage as coverage
import matched_diagnostics as diagnostics
import numpy as np
from context_study import read
from encoding_study import save
from official_reference import no_network
from report import KEYS, TASKS
from scipy.spatial import cKDTree
from walkthrough_reference import BANK, sha


def groups(x):
    width, low, missing = (x[:, KEYS.index(k)] for k in ("width", "categorical", "missing"))
    return {
        "narrow": width <= 4,
        "small": (width > 4) & (width <= 16),
        "medium": (width > 16) & (width <= 64),
        "wide": width > 64,
        "none": low == 0,
        "few": (low > 0) & (low <= 0.25),
        "many": low > 0.25,
        "complete": missing == 0,
        "missing": missing > 0,
    }


def reach(anchor, pool, radius):
    """Average over all equal-size draws without replacement, holding each anchor fixed."""
    if len(pool) < len(anchor):
        raise ValueError("population smaller than the anchor draw")
    membership = np.ones((len(pool), 1), dtype=np.int32)
    counts = coverage.hit_counts(pool, membership, anchor, radius)[:, 0]
    expected = coverage.probabilities(len(pool), len(anchor))[counts]
    return {"full": counts > 0, "expected": expected}


def sample(x, n):
    return x[np.random.default_rng(366).permutation(len(x))[:n]]


def radii(anchor):
    return cKDTree(anchor).query(anchor, k=4)[0][:, 3]


def hits(anchor, pool, radius):
    return cKDTree(pool).query(anchor)[0] <= radius


def compare(anchor, pools):
    if len(anchor) < 4 or anchor.shape[1:] != (len(KEYS),):
        raise ValueError("insufficient or incompatible anchor sample")
    if any(not np.isfinite(x).all() for x in (anchor, *pools.values())):
        raise ValueError("nonfinite descriptors")
    scale = np.maximum(anchor.std(0), coverage.FLOORS[: len(KEYS)])
    a = anchor / scale
    radius = radii(a)
    out = {}
    chosen = {}
    buckets = groups(anchor)
    for name, pool in pools.items():
        b = pool / scale
        stats = reach(a, b, radius)
        sub = chosen[name] = sample(b, len(a))
        primary = hits(a, sub, radius)
        full = stats["full"]
        if np.any(primary & ~full) or np.any(stats["expected"] > full):
            raise ValueError("sample exceeds the full support")
        out[name] = dict(
            primary=float(primary.mean()),
            expected=float(stats["expected"].mean()),
            full=float(full.mean()),
            groups={
                group: [int(mask.sum()), int(primary[mask].sum()), int(full[mask].sum())]
                for group, mask in buckets.items()
            },
            omit={},
        )
    for j, key in enumerate(KEYS):
        target = np.delete(a, j, axis=1)
        radius = radii(target)
        for name, sub in chosen.items():
            value = hits(target, np.delete(sub, j, axis=1), radius)
            out[name]["omit"][key] = float(value.mean())
    return out


def confirm(current, recorded, label):
    if current.keys() != recorded.keys():
        raise ValueError("different coverage populations")
    for name, values in current.items():
        if round(values["primary"], 6) != recorded[name][label]:
            raise ValueError(f"coverage replay disagrees for {name} and {label}")


def summarize(panels):
    """Panel means for total coverage. Group counts retain the exact denominators."""
    if len(panels) != 32 or any(p.keys() != panels[0].keys() for p in panels):
        raise ValueError("incomplete coverage replay")
    result = {}
    for name, row in panels[0].items():
        measurements = [p[name] for p in panels]
        counts = {}
        for group in row["groups"]:
            total = np.sum([m["groups"][group] for m in measurements], axis=0)
            counts[group] = [int(x) for x in total]
        result[name] = {
            k: float(np.mean([m[k] for m in measurements])) for k in ("primary", "expected", "full")
        }
        result[name]["omit"] = {
            key: float(np.mean([m["omit"][key] for m in measurements])) for key in KEYS
        }
        result[name]["groups"] = counts
    return result


def descriptors(rows, task):
    selected = [r for r in rows if r["accepted"] and r["task"] == task and "scores" in r]
    return np.asarray([[r["features"][k] for k in KEYS] for r in selected])


def assess(args):
    record = read(args.root / "matched-historical.json")
    raw = (args.root / "matched-historical.jsonl").read_bytes()
    if (
        record["seal"] != args.seal
        or record["historical_panels"] != BANK
        or sha(raw) != record["details"]
    ):
        raise ValueError("incompatible historical coverage report")
    pairs, draws = diagnostics.inputs(args.root, args.seal, args.pool, args.bank)
    history = [json.loads(line) for line in raw.splitlines()]
    result = {}
    for task, label in zip(TASKS, ("clf", "reg"), strict=True):
        pools = {k: descriptors(rows, task) for k, rows in draws.items()}
        panels = []
        for (entry, anchor, baseline), saved in zip(pairs, history, strict=True):
            if saved["seed"] != entry["seed"]:
                raise ValueError("unexpected historical panel")
            a = descriptors(anchor, task)
            native = descriptors(baseline, task)
            size = min(map(len, (a, native, *pools.values())))
            current = compare(sample(a, size), dict(native=native, **pools))
            confirm(current, saved["values"], label)
            panels.append(current)
            print(f"task={task} panel={len(panels)}/32", flush=True)
        result[task] = summarize(panels)
    return dict(
        diagnostic_only=True,
        historical_panels=BANK,
        seal=args.seal,
        replay=record["details"],
        comparisons=result,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pool", "bank", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    save(args.out, assess(args))
