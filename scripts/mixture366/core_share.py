"""Measure unchanged graph responses, augmented graph responses and non-graph tasks separately."""

import argparse
import csv
import json
import multiprocessing as mp
from itertools import product
from pathlib import Path

import numpy as np
from allocation import FLOORS, PAIRS, controls, matrix, measure, order, select
from breadth_screen import NEIGHBORS, TASKS
from robust_report import save


def role(r):
    if r["family"] != "graph-augmented":
        return 2
    return 0 if r["operation"] == "native" else 1


def settings(task):
    if task == TASKS[0]:
        return [(n, c) for n in range(304, 405, 8) for c in range(0, 81, 16) if n + c <= 404]
    return [(n, 0) for n in range(168, 202, 4)]


def plans(rows, task, *, grid=settings):
    ok = sorted(
        [r for r in rows if r["accepted"] and r["task"] == task], key=lambda r: r["address"]
    )
    length = 672 if task == TASKS[0] else 336
    features = matrix(ok, False)
    labels = np.array([role(r) for r in ok])
    groups = [np.flatnonzero(labels == i) for i in range(3)]
    result = {}
    for k in NEIGHBORS:
        overall = order(features, "relative", neighbors=k)
        global_order = [overall[labels[overall] == j] for j in range(3)]
        separate = [
            g[order(features[g], "relative", neighbors=k)] if len(g) > k else g for g in groups
        ]
        for mode, rank in enumerate((global_order, separate)):
            for n, c in grid(task):
                counts = (n, c, length - n - c)
                if any(len(part) < count for part, count in zip(rank, counts, strict=True)):
                    raise ValueError("insufficient core stratum")
                ids = np.sort(
                    np.concatenate([part[:count] for part, count in zip(rank, counts, strict=True)])
                )
                result[k, mode, n, c] = ids
    return ok, result


def original(args, pair):
    panels, all_rows = controls(
        args.root / "grid", args.prior, args.difficulty, args.frontier, pair
    )
    plan = json.loads((args.root / "frozen.json").read_bytes())["plans"]["breadth"]
    rows = []
    for c in all_rows:
        task = c[0]["task"]
        r = select(c, *plan[task][:3])
        native = task == TASKS[1] or (c[1] is not None and r is c[1]["row"])
        rows.append(dict(r, operation="native" if native else "altered"))
    return [(a, b) for a, b, _ in panels], rows


def run(job, *, source=original, grid=settings):
    args, pair = job
    panels, rows = source(args, pair)
    for task in TASKS:
        pool, arms = plans(rows, task, grid=grid)
        index = np.stack(list(arms.values()))
        for seed, (a, b) in zip(pair, panels, strict=True):
            anchor = [r for r in a if r["accepted"] and r["task"] == task]
            n = min(
                len(anchor), sum(r["accepted"] and r["task"] == task for r in b), index.shape[1]
            )
            values = measure(matrix(anchor, False), matrix(pool, False), index, n, FLOORS)
            probes = measure(matrix(anchor, True), matrix(pool, True), index, n, [0.01] * 4)
            with (args.out / f"{seed}-{task}.csv").open("x") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(
                    ["k", "separate", "native", "curved", "primary", "lower", "behavior"]
                )
                for i, key in enumerate(arms):
                    writer.writerow(
                        [*key, values[i, 0], np.quantile(values[i], 0.1), np.median(probes[i])]
                    )
            print(seed, task, len(arms), flush=True)


def rank(out, pairs=PAIRS):
    scores = []
    for task, limit in zip(TASKS, (0.85, 0.80), strict=True):
        data = {}
        for pair in pairs:
            for seed in pair:
                with (out / f"{seed}-{task}.csv").open() as stream:
                    for r in csv.DictReader(stream):
                        key = tuple(int(r[k]) for k in ("k", "separate", "native", "curved"))
                        data.setdefault(key, []).append(
                            [float(r[k]) for k in ("primary", "lower", "behavior")]
                        )
        scores.append({})
        for key, rows in data.items():
            if len(rows) != 2 * len(pairs):
                raise ValueError("missing panel")
            m = np.array(rows)
            scores[-1][key] = (float(m[:, :2].min()) - limit, float(m[:, 2].min()))
    x, y = scores
    eligible = [
        (a, b) for a, b in product(x, y) if 504 <= a[2] + b[2] <= 604 and a[2] + a[3] + b[2] <= 604
    ]
    valid = [(a, b) for a, b in eligible if min(x[a][0], y[b][0]) >= 0]

    def pack(key):
        a, b = key
        return dict(
            classification=a,
            regression=b,
            native=a[2] + b[2],
            augmented=a[3],
            other=1008 - a[2] - a[3] - b[2],
            margins=[x[a][0], y[b][0]],
            behavior=[x[a][1], y[b][1]],
        )

    result = dict(counts=[len(x), len(y)], eligible=len(eligible), valid=len(valid))
    if valid:
        result["margin"] = pack(max(valid, key=lambda p: min(x[p[0]][0], y[p[1]][0])))
        result["behavior"] = pack(max(valid, key=lambda p: min(x[p[0]][1], y[p[1]][1])))
        result["native"] = pack(
            max(valid, key=lambda p: (p[0][2] + p[1][2], min(x[p[0]][0], y[p[1]][0])))
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    with mp.get_context("fork").Pool(3) as pool:
        pool.map(run, [(args, pair) for pair in PAIRS])
    save(args.out / "plans.json", rank(args.out))
