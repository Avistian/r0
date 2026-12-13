"""Measure reference support attributable to individual families in a fixed sample."""

import argparse
import json
from pathlib import Path

import numpy as np
from balance_decision import deliveries
from breadth_screen import inclusive_neighbors
from effective import write_csv
from report import KEYS, TASKS
from scipy.spatial import cKDTree


def credit(neighbors, groups):
    families = sorted(set(groups))
    support = {name: np.zeros(3) for name in families}
    covered = 0
    for ids in neighbors:
        hits = {groups[i] for i in ids}
        if hits:
            covered += 1
            for name in hits:
                support[name] += [1, len(hits) == 1, 1 / len(hits)]
    if not np.isclose(sum(row[2] for row in support.values()), covered):
        raise ValueError("unreconciled family support")
    return covered, support


def sample(rows, task, n, seed):
    pool = [r for r in rows if r["accepted"] and r["task"] == task]
    return [pool[j] for j in np.random.default_rng(seed).permutation(len(pool))[:n]]


def features(rows):
    return np.array([[r["features"][k] for k in KEYS] for r in rows])


def run(out):
    records = []
    for pair, panels, inv in deliveries(out):
        for seed, (anchor, _) in zip(pair, panels, strict=True):
            metrics = json.loads((out / str(pair[0]) / f"{seed}.json").read_bytes())
            for task in TASKS:
                n = metrics["native"]["after"][task]["n"]
                for repeat in range(366, 386):
                    a = features(sample(anchor, task, n, repeat))
                    scale = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
                    a /= scale
                    radius = cKDTree(a).query(a, k=4)[0][:, 3]
                    for name, rows in inv.items():
                        group = sample(rows, task, n, repeat)
                        neighbors = inclusive_neighbors(features(group) / scale, a, radius)
                        labels = [
                            r["family"]
                            if r["family"] != "graph-augmented"
                            else "graph-" + r["operation"]
                            for r in group
                        ]
                        count, support = credit(neighbors, labels)
                        after = metrics[name]["after"][task]
                        if repeat == 366 and abs(count / n - after["coverage"]) > 1e-6:
                            raise ValueError("unmatched reference coverage")
                        for family, (any_hit, only, shared) in support.items():
                            records.append(
                                dict(
                                    panel=seed,
                                    repeat=repeat,
                                    policy=name,
                                    task=task,
                                    family=family,
                                    n=n,
                                    sampled=labels.count(family),
                                    any_hit=int(any_hit),
                                    exclusive=int(only),
                                    credit=shared,
                                )
                            )
    write_csv(out / "contributions.csv", records)
    summary = []
    for key in sorted({(r["policy"], r["task"], r["family"]) for r in records}):
        rows = [r for r in records if (r["policy"], r["task"], r["family"]) == key]
        summary.append(
            dict(
                policy=key[0],
                task=key[1],
                family=key[2],
                **{
                    k: round(sum(r[k] / r["n"] for r in rows) / 80, 6)
                    for k in ("sampled", "any_hit", "exclusive", "credit")
                },
            )
        )
    write_csv(out / "families.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
