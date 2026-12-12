"""Audit TabArena v0.1 predictor width and class count after synthetic selection."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
from confirm import digest
from report import TASKS
from robust_report import finalists, save, shortlist
from robust_search import FRESH
from robust_tasks import test_panel


def bucket(width, classes):
    return bisect_left([4, 8, 16, 32, 64], width), classes


def audit(rows, panel):
    out = {}
    for task in TASKS:
        targets = {
            r["did"]: bucket(r["predictors"], r["classes"])
            for r in rows
            if (r["classes"] == 0) == (task == TASKS[1])
        }
        distribution = Counter(targets.values())
        pools = {
            name: [
                bucket(r["features"]["width"], r["classes"])
                for r in records
                if r["accepted"] and r["task"] == task
            ]
            for name, records in panel.items()
        }
        n = min(map(len, pools.values()))
        results = {}
        for name, pool in pools.items():
            samples = [
                Counter(pool[i] for i in np.random.default_rng(s).permutation(len(pool))[:n])
                for s in range(366, 466)
            ]
            counts = np.array([[c[k] for k in targets.values()] for c in samples])
            results[name] = dict(
                matched=n,
                distance_tv=float(
                    np.mean(
                        [
                            sum(
                                abs(c[k] / n - distribution[k] / len(targets))
                                for k in c.keys() | distribution.keys()
                            )
                            / 2
                            for c in samples
                        ]
                    )
                ),
                one=float((counts >= 1).sum(axis=1).mean()),
                five=float((counts >= 5).sum(axis=1).mean()),
                mean_support=counts.mean(axis=0).tolist(),
            )
        out[task] = dict(ids=list(targets), profiles=results)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("--split", action="store_true")
    args = parser.parse_args()
    expected = "47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0"
    if digest(args.table) != expected:
        raise ValueError("TabArena table changed")
    with args.table.open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if (
        len(rows) != 51
        or len({r["did"] for r in rows}) != 51
        or sum(r["classes"] == 0 for r in rows) != 13
        or any(
            r["rows"] < 678 or r["predictors"] < 1 or r["classes"] not in (0, *range(2, 11))
            for r in rows
        )
    ):
        raise ValueError("unexpected TabArena descriptors")
    root = args.root
    folder = root / "review"
    if args.split:
        source = folder / "tasks-test.json"
        packet = json.loads(source.read_bytes())
        if packet["selection"] != digest(root / "tasks.json") or any(
            digest(root / "next" / "36740" / p) != sha for p, sha in packet["hashes"].items()
        ):
            raise ValueError("changed fourth panel")
        _, panel = test_panel(root)
    else:
        source = folder / "best.json"
        packet = json.loads(source.read_bytes())
        if packet["freeze"] != digest(root / "frozen.json") or any(
            digest(root / p) != sha for p, sha in packet["hashes"].items()
        ):
            raise ValueError("changed panel")
        _, panel = finalists(root, FRESH, shortlist(root)[1])
    save(
        folder / ("arena-split.json" if args.split else "arena.json"),
        dict(source=digest(source), table=digest(args.table), results=audit(rows, panel)),
    )
