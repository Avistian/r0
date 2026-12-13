"""Cross wide, narrow, nonuniform masking and heavy tails without selecting on real tables."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from allocation import FLOORS, matrix, measure
from breadth_audit import TASKS, inputs
from confirm import digest
from effective import validate, write_csv
from joint_open import compare
from joint_validation import checked
from portfolio import ledger
from report import summary
from robust_report import save
from wide_score import pick, ranked, wide_order

GRID = list(
    product((0, 6, 12, 18, 24, 30, 36, 48, 60), (0, 9, 15), (0, 12, 24, 36), (0, 12, 24, 36))
)


def bank(o, w, j):
    root = o / f"bank{j}"
    offsets, panels, raw = checked(root, w, j)
    removed = set(np.random.default_rng([37203, j]).permutation(200)[:20])
    regular = [r for i, r in enumerate(raw["breadth"]) if i // 12 not in removed]
    supplements = []
    for name in ["wide", "shape"]:
        source = o / f"{name}{j}"
        path = source / "probe.jsonl"
        if digest(path) != json.loads((source / "receipt.json").read_bytes())["records"]:
            raise ValueError("changed supplement")
        rows = list(ledger(path))
        if len(rows) != 120 or any("error" in r for r in rows):
            raise ValueError("unscored supplement")
        supplements.append(rows)
    pool = regular + supplements[0] + supplements[1]
    validate(pool)
    if len(pool) != 2400:
        raise ValueError("different proposal budget")
    return offsets, panels, regular, *supplements


def candidates(base, wide, shape):
    ranked_rows = {t: ranked(base, t) for t in TASKS}
    groups = {
        t: [
            wide_order(wide, t),
            *[
                [r for r in shape if r["operation"] == op and r["task"] == t and r["accepted"]]
                for op in ("narrow", "masked", "tail")
            ],
        ]
        for t in TASKS
    }
    for key in GRID:
        extra = {}
        for task, m in zip(TASKS, (2, 1), strict=True):
            extra[task] = [
                r for rows, n in zip(groups[task], key, strict=True) for r in rows[: n * m // 3]
            ]
        if any(len(extra[t]) != m * sum(key) // 3 for t, m in zip(TASKS, (2, 1), strict=True)):
            continue
        yield key, pick(ranked_rows, extra, sum(key))


def run(args):
    o, j = args.out, args.block
    offsets, panels, base, wide, shape = bank(o, args.numeric, j)
    pool = base + wide + shape
    raw = summary([dict(r, delivered=False) for r in pool])
    out = o / f"cross{j}"
    out.mkdir()
    choices = dict(candidates(base, wide, shape))
    if not choices:
        raise ValueError("empty grid")
    save(
        out / "receipt.json",
        dict(
            proposals=raw,
            policies=len(choices),
            missing=[k for k in GRID if k not in choices],
            median_source_s=float(np.median([r["seconds"] for r in pool])),
        ),
    )
    ids = {r["address"]: i for i, r in enumerate(pool)}
    policies = np.array([[ids[r["address"]] for r in selected] for selected in choices.values()])
    np.save(out / "delivery.npy", policies, allow_pickle=False)
    keys = [dict(zip(("wide", "narrow", "masked", "tail"), k, strict=True)) for k in choices]
    jobs = []
    for seed, (a, b) in zip(offsets, panels, strict=True):
        scores = [k.copy() for k in keys]
        for t in TASKS:
            target = [r for r in a if r["accepted"] and r["task"] == t]
            accepted = [r for r in pool if r["accepted"] and r["task"] == t]
            lookup = {r["address"]: i for i, r in enumerate(accepted)}
            dx = np.array(
                [
                    [lookup[r["address"]] for r in chosen if r["task"] == t]
                    for chosen in choices.values()
                ]
            )
            n = min(len(target), sum(r["accepted"] and r["task"] == t for r in b), dx.shape[1])
            features = measure(matrix(target, False), matrix(accepted, False), dx, n, FLOORS)
            response = measure(matrix(target, True), matrix(accepted, True), dx, n, [0.01] * 4)
            for record, x, y in zip(scores, features, response, strict=True):
                record[t] = x[0]
                record[t + "_q10"] = np.quantile(x, 0.1)
                record[t + "_probe"] = np.median(y)
            jobs.append((seed, t, a, b, accepted, dx))
        write_csv(out / f"{seed}.csv", scores)
    print(j, "synthetic", len(choices), flush=True)
    local = inputs(args)
    for seed, t, a, b, accepted, dx in jobs:
        names, hits = compare(t, a, b, accepted, dx, local)
        write_csv(
            out / f"{seed}-{t}.csv",
            [
                dict(key, **dict(zip(names, v / 100, strict=True)))
                for key, v in zip(keys, hits, strict=True)
            ],
        )
    print(j, "external", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12))
    for key in ("cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    run(p.parse_args())
