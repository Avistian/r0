"""Recount feature matches with dense distances, without the KD-tree scorer."""

import argparse
import json
from pathlib import Path

import numpy as np
from concentrated import load
from confirm import digest
from effective import write_csv
from extra_real import SEEDS
from joint_validation import checked
from local_extension import inputs
from paired_report import csv_rows
from report import KEYS, TASKS
from scipy.spatial.distance import cdist


def selected(o, j, raw):
    shared = [r for part in load(o, j) for r in part]
    result = {}
    for key in ("primary", "control", "nine"):
        ledger = csv_rows(o / f"paired{j}/{key}-delivery.csv")
        ids = {r["identity"] for r in ledger if r["delivered"] == "1"}
        source = raw["breadth"] if key == "control" else shared
        result[key] = sorted(
            (r for r in source if r["identity"] in ids), key=lambda r: r["address"]
        )
        if len(result[key]) != 1008 or len(ids) != 1008:
            raise ValueError("unexpected delivery")
    return result


def direct(pools, task, tables):
    def array(features):
        return np.array([[f[k] for k in KEYS] for f in features])

    data = {
        key: array(r["features"] for r in rows if r["task"] == task and r["accepted"])
        for key, rows in pools.items()
    }
    count = min(map(len, data.values()))
    totals = {k: np.zeros(len(tables), dtype=int) for k in data if k != "anchor"}
    for i, seed in enumerate(SEEDS):
        features = array(v[i] for v in tables.values())
        sampled = {
            k: x[np.random.default_rng(seed).permutation(len(x))[:count]] for k, x in data.items()
        }
        scale = np.maximum(
            sampled["anchor"].std(axis=0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001]
        )
        anchor = sampled["anchor"] / scale
        nearest = anchor[cdist(features / scale, anchor).argmin(axis=1)]
        limit = np.sort(cdist(nearest, anchor), axis=1)[:, 3]
        for k in totals:
            totals[k] += cdist(features / scale, sampled[k] / scale).min(axis=1) <= limit
    return totals


def run(args):
    o = args.root
    tables = inputs(args.sklearn_data, args.plotly_data, args.lab_data)
    hits = args.out / "hits.csv"
    if digest(hits) != json.loads((args.out / "sources.json").read_bytes())["files"][hits.name]:
        raise ValueError("changed hits")
    rows = csv_rows(hits)
    result = []
    for j in range(48, 64):
        offsets, panels, raw = checked(o / f"bank{j}", args.numeric, j)
        chosen = selected(o, j, raw)
        for seed, (a, b) in zip(offsets, panels, strict=True):
            checked_counts = 0
            for task in TASKS:
                totals = direct(dict(anchor=a, native=b, **chosen), task, tables[task])
                for i, name in enumerate(tables[task]):
                    (entry,) = [r for r in rows if int(r["seed"]) == seed and r["name"] == name]
                    if any(int(entry[k]) != counts[i] for k, counts in totals.items()):
                        raise ValueError("independent recount failed")
                    checked_counts += len(totals)
            result.append(dict(block=j, seed=seed, matched=checked_counts))
        print(j, flush=True)
    write_csv(args.out / "recount.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "sklearn_data", "plotly_data", "lab_data", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
