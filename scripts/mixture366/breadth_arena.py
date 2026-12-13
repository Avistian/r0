"""Count matched samples with at least five neighbors for each TabArena descriptor."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from arena366 import bucket
from breadth_audit import PAIRS, TASKS, build, load_dev
from confirm import digest
from robust_control import SOURCE


def counts(args):
    plans = json.loads((args.root / "frozen.json").read_bytes())["plans"]
    desc = SOURCE.parent / "robust/tabarena.csv"
    if (
        digest(desc)
        != json.loads((SOURCE.parent / "difficulty/profiles.json").read_bytes())["files"][desc.name]
    ):
        raise ValueError("unexpected TabArena descriptors")
    with desc.open() as stream:
        rows = list(csv.DictReader(stream))
    names = ["native", *plans]
    totals = {r["did"]: dict.fromkeys(names, 0) for r in rows}
    for pair in PAIRS:
        panels, raw = load_dev(args, pair, plans)
        inv = {n: build(raw[n], p)[0] for n, p in plans.items()}
        for _, base in panels:
            for task in TASKS:
                pools = {
                    n: [
                        bucket(r["features"]["width"], r["classes"])
                        for r in records
                        if r["accepted"] and r["task"] == task
                    ]
                    for n, records in dict(native=base, **inv).items()
                }
                size = min(map(len, pools.values()))
                for name, pool in pools.items():
                    support = Counter()
                    for seed in range(366, 466):
                        ids = np.random.default_rng(seed).permutation(len(pool))[:size]
                        sample = Counter(pool[i] for i in ids)
                        support.update(k for k, v in sample.items() if v >= 5)
                    for r in rows:
                        if (int(r["classes"]) == 0) == (task == TASKS[1]):
                            totals[r["did"]][name] += support[
                                bucket(int(r["predictors"]), int(r["classes"]))
                            ]
    with args.out.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*rows[0], *names])
        for r in rows:
            writer.writerow([*r.values(), *totals[r["did"]].values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "out"):
        p.add_argument(key, type=Path)
    counts(p.parse_args())
