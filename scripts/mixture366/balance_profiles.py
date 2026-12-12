"""Reconcile per-dataset support for each frozen mix against the scalar audits."""

import argparse
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
from arena366 import bucket
from balance_decision import deliveries
from breadth_audit import TASKS, inputs
from effective import write_csv
from open_profiles import cell
from robust_report import save


def refine(width, key):
    return bisect_left([4, 8, 16, 32, 64, 128, 256, 512], width), key[1]


def hits(rows, size):
    bins = [
        (
            cell(r["features"]["width"], r["features"]["missing"]),
            bucket(r["features"]["width"], r["classes"]),
        )
        for r in rows
    ]
    bins = [
        (a, b, refine(r["features"]["width"], a), refine(r["features"]["width"], b))
        for (a, b), r in zip(bins, rows, strict=True)
    ]
    result = Counter()
    for seed in range(366, 466):
        ids = np.random.default_rng(seed).permutation(len(rows))[:size]
        for j in range(4):
            counts = Counter(bins[i][j] for i in ids)
            result.update((j, k) for k, v in counts.items() if v >= 5)
    return result


def run(args):
    _, meta, arena = inputs(args)
    targets = {
        (group, t, key): (0, cell(w, m))
        for group, entries in meta.items()
        for key, (t, _, w, m, _) in entries.items()
    }
    for r in arena:
        t = TASKS[int(r["classes"] == 0)]
        targets["TabArena", t, r["did"]] = (1, bucket(r["predictors"], r["classes"]))
    widths = {
        (group, t, key): w
        for group, entries in meta.items()
        for key, (t, _, w, _, _) in entries.items()
    }
    for r in arena:
        widths["TabArena", TASKS[int(r["classes"] == 0)], r["did"]] = r["predictors"]
    totals = {k: Counter() for k in targets}
    refined = {k: Counter() for k in targets}
    report = {}
    for pair, panels, inv in deliveries(args.out):
        for seed, (_, base) in zip(pair, panels, strict=True):
            scores = json.loads((args.out / str(pair[0]) / f"{seed}-open.json").read_bytes())
            report[seed] = {}
            for t in TASKS:
                pools = {
                    n: [r for r in rows if r["accepted"] and r["task"] == t]
                    for n, rows in dict(reference=base, **inv).items()
                }
                size = min(map(len, pools.values()))
                for name, pool in pools.items():
                    support = hits(pool, size)
                    sums = Counter()
                    for key, bin_id in targets.items():
                        group, task, _ = key
                        if task == t:
                            count = support[bin_id]
                            totals[key][name] += count
                            i, old = bin_id
                            strict = support[i + 2, refine(widths[key], old)]
                            if strict > count or (widths[key] <= 64 and strict != count):
                                raise ValueError("inconsistent width refinement")
                            refined[key][name] += strict
                            sums[group + "_" + t] += count
                    for field, value in sums.items():
                        if name != "reference" and scores[name][field] != value / 100:
                            raise ValueError((seed, name, field))
                        report[seed].setdefault(name, {})[field] = value / 100
    records = [dict(group=g, task=t, dataset=k, **counts) for (g, t, k), counts in totals.items()]
    write_csv(args.out / "profiles.csv", records)
    write_csv(args.out / "tabarena.csv", [r for r in records if r["group"] == "TabArena"])
    detail = [
        dict(group=g, task=t, dataset=k, predictors=widths[g, t, k], **counts)
        for (g, t, k), counts in refined.items()
    ]
    write_csv(args.out / "refined.csv", detail)
    write_csv(args.out / "tabarena-refined.csv", [r for r in detail if r["group"] == "TabArena"])
    save(args.out / "profiles.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())
