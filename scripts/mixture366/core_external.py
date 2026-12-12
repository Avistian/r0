"""Preserve open-data comparisons for every admissible core allocation."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from breadth_audit import inputs
from confirm import digest
from core_share import PAIRS, TASKS, controls, plans, select
from effective import write_csv
from frontier_external import measure
from robust_report import save


def frontier(values, keep):
    candidates = np.unique(values[keep], axis=0)
    good = set()
    for v in candidates:
        if not ((candidates >= v).all(axis=1) & (candidates > v).any(axis=1)).any():
            good.add(tuple(v))
    return np.array([int(ok and tuple(v) in good) for ok, v in zip(keep, values, strict=True)])


def run(args):
    tables, metadata, arena = inputs(args)
    plan = json.loads((args.root / "frozen.json").read_bytes())["plans"]["breadth"]
    data = [{}, {}]
    fields = {}
    for pair in PAIRS:
        refs, records = controls(
            args.root / "grid", args.prior, args.difficulty, args.frontier, pair
        )
        for t, task in enumerate(TASKS):
            rows = []
            for c in records:
                if c[0]["task"] == task:
                    r = select(c, *plan[task][:3])
                    unchanged = t or (c[1] is not None and r is c[1]["row"])
                    rows.append(dict(r, operation="native" if unchanged else "altered"))
            pool, arms = plans(rows, task)
            selected = np.stack(list(arms.values()))
            for seed, (a, b, _) in zip(pair, refs, strict=True):
                native = [r for r in b if r["task"] == task]
                index = np.zeros((len(arms) + 1, len(native)), dtype=np.int32)
                index[0] = np.arange(1, len(native) + 1)
                index[1:, : selected.shape[1]] = selected + len(native) + 1
                pad = dict(task="padding", accepted=False, classes=0)
                fields[task], hits = measure(
                    task,
                    a,
                    [pad, *native, *pool],
                    index,
                    metadata,
                    arena,
                    list(tables[task].values()),
                )
                with (args.out / f"{seed}-{task}.csv").open() as stream:
                    for key, r, v in zip(arms, csv.DictReader(stream), hits[1:], strict=True):
                        if key != tuple(int(r[k]) for k in ("k", "separate", "native", "curved")):
                            raise ValueError("unmatched settings")
                        data[t].setdefault(key, []).append(
                            [float(r["primary"]), float(r["lower"]), *v]
                        )
        print(pair, flush=True)
    records = []
    names = fields[TASKS[0]] + fields[TASKS[1]]
    vectors = []
    for a, b in product(*data):
        if not 504 <= a[2] + b[2] <= a[2] + a[3] + b[2] <= 604:
            continue
        x, y = np.array(data[0][a]), np.array(data[1][b])
        c, r = x[:, :2].min(), y[:, :2].min()
        records.append(
            dict(
                classification="-".join(map(str, a)),
                regression="-".join(map(str, b)),
                min_clf=c,
                min_reg=r,
                passed=int(c >= 0.85 and r >= 0.8),
            )
        )
        vectors.append(np.hstack((x[:, 2:], y[:, 2:])))
    keep = np.array([r["passed"] == 1 for r in records])
    if len(records) != 11304 or keep.sum() != 264:
        raise ValueError("unexpected eligibility")
    counts = {}
    for prefix, v, scale in [
        ("mean", np.sum(vectors, axis=1), 600),
        ("floor", np.min(vectors, axis=1), 100),
    ]:
        for record, scores in zip(records, v, strict=True):
            record.update(
                {prefix + "_" + n: round(x / scale, 6) for n, x in zip(names, scores, strict=True)}
            )
        for tag, mask in [("all", np.ones(len(records), bool)), ("passing", keep)]:
            flags = frontier(v, mask)
            key = prefix + "_" + tag
            counts[key] = int(flags.sum())
            for record, flag in zip(records, flags, strict=True):
                record[key] = flag
    path = args.out / "leaderboard.csv"
    write_csv(path, records)
    save(
        args.out / "manifest.json",
        dict(
            files={p.name: digest(p) for p in sorted(args.out.glob("367*.csv"))},
            settings=digest(args.out / "plans.json"),
            counts=counts,
            leaderboard=digest(path),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())
