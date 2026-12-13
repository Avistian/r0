"""Reconcile each catalog member against the frozen paired comparison."""

import argparse
from collections import Counter
from pathlib import Path

from balance_profiles import bucket, cell, hits, refine
from breadth_audit import inputs
from direct_coverage import selection
from effective import write_csv
from joint_validation import checked
from numeric_validation import packet, select
from report import TASKS
from shape_decision import read


def reconcile(targets, support, t, expected):
    counts = {}
    sums = Counter()
    for key, band in targets.items():
        group, task, _ = key
        if task != t:
            continue
        counts[key] = support[band]
        sums[f"{group}_{t}"] += counts[key]
    if {k: v / 100 for k, v in sums.items()} != {
        k: v for k, v in expected.items() if k.endswith("_" + t)
    }:
        raise ValueError("unmatched catalog totals")
    return counts


def run(args):
    o, w = args.root, args.numeric
    _, meta, arena = inputs(args)
    targets = {}
    widths = {}
    for group, entries in meta.items():
        for key, (task, _, width, m, _) in entries.items():
            targets[group, task, key] = (2, refine(width, cell(width, m)))
            widths[group, task, key] = width
    for r in arena:
        width, classes = r["predictors"], r["classes"]
        key = ("TabArena", TASKS[int(classes == 0)], str(r["did"]))
        targets[key] = (3, refine(width, bucket(width, classes)))
        widths[key] = width
    totals = {key: Counter() for key in targets}
    for j in range(48, 64):
        folder = o / f"paired{j}"
        offsets, panels, raw = checked(o / f"bank{j}", w, j)
        chosen = {k: selection(o, j, folder, k) for k in ("primary", "nine")}
        chosen["control"] = select(raw["breadth"], packet(w))["mix-6"]
        for seed, (_, baseline) in zip(offsets, panels, strict=True):
            scores = read(folder / f"{seed}-refined.json")
            for t in TASKS:
                size = sum(r["accepted"] and r["task"] == t for r in baseline)
                for k, rows in dict(native=baseline, **chosen).items():
                    pool = [r for r in rows if r["accepted"] and r["task"] == t]
                    counts = reconcile(targets, hits(pool, min(size, len(pool))), t, scores[k])
                    for key, v in counts.items():
                        totals[key][k] += v
        print(j, flush=True)
    args.out.mkdir()
    for group, t in sorted({k[:2] for k in targets}):
        rows = [
            dict(
                dataset=key[2],
                predictors=widths[key],
                band=band[1][0],
                criterion=band[1][1],
                **{k: v for k, v in totals[key].items()},
            )
            for key, band in targets.items()
            if key[:2] == (group, t)
        ]
        for start in range(0, len(rows), 150):
            write_csv(args.out / f"{group}-{t}-{start // 150 + 1}.csv", rows[start : start + 150])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "numeric", "out", "cache", "openml"):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())
