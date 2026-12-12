"""Independently fill the three nominated policies and replay their development scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from balance import GROUPS, source
from breadth_audit import TASKS, external, inputs
from core_audit import fill
from robust_report import metrics, save


def choose(rows, plan, slots=()):
    return sorted(
        [r for t in TASKS for r in fill(rows, t, plan[t], slots)], key=lambda r: r["address"]
    )


def replay(args):
    local = inputs(args)
    plans = json.loads((args.out / "plans.json").read_bytes())
    names = ("margin", "behavior", "native")
    scores = {n: [] for n in names}
    for pair in GROUPS:
        panels, rows = source(args, pair)
        inv = {"core-" + n: choose(rows, plans[n]) for n in names}
        for seed, (a, b) in zip(pair, panels, strict=True):
            actual = metrics(dict(native=b, **inv), a)
            opened = external(inv, a, b, *local)
            for task in TASKS:
                with (args.out / f"{seed}-{task}.csv").open() as stream:
                    grid = {
                        tuple(int(r[c]) for c in ("k", "separate", "native", "curved")): r
                        for r in csv.DictReader(stream)
                    }
                for name in names:
                    result = actual["core-" + name]
                    row = grid[tuple(plans[name][task])]
                    expected = [float(row[c]) for c in ("primary", "lower", "behavior")]
                    observed = [
                        result["after"][task]["coverage"],
                        result["sensitivity"][task]["q10"],
                        result["sensitivity"][task]["behavior"],
                    ]
                    if not np.allclose(expected, observed, rtol=0, atol=1e-6):
                        raise ValueError((seed, task, name, expected, observed))
            for n in names:
                scores[n].append(opened["core-" + n])
            print(seed, flush=True)
    save(args.out / "scalar.json", scores)


def verify(out):
    plans = json.loads((out / "plans.json").read_bytes())
    scores = json.loads((out / "scalar.json").read_bytes())
    lookup = {tuple("-".join(map(str, plans[n][t])) for t in TASKS): n for n in scores}
    with (out / "leaderboard.csv").open() as stream:
        for r in csv.DictReader(stream):
            name = lookup.pop(tuple(r[t] for t in TASKS), None)
            if not name:
                continue
            for key in scores[name][0]:
                if key.startswith("native_rows"):
                    continue
                vals = [s[key] for s in scores[name]]
                for method, expected in (("mean", np.mean(vals)), ("floor", min(vals))):
                    if abs(float(r[method + "_" + key]) - expected) > 1e-6:
                        raise ValueError((name, key, method, expected))
    if lookup:
        raise ValueError("missing contender")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "prior",
        "difficulty",
        "frontier",
        "breadth",
        "width",
        "out",
        "cache",
        "openml",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    args = p.parse_args()
    if not (args.out / "scalar.json").exists():
        replay(args)
    verify(args.out)
