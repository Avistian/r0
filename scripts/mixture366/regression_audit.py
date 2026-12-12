"""Decompose matched real regression misses for a frozen recipe, without ranking."""

import argparse
import json
from pathlib import Path

import numpy as np
from extra_real import SEEDS, contexts
from report import KEYS
from robust_report import finalists, save
from robust_tasks import test_panel
from scipy.spatial import cKDTree


def inspect(panel, anchor, tables):
    def matrix(rows):
        return np.array([[r[k] for k in KEYS] for r in rows])

    features = {
        name: matrix(r["features"] for r in rows if r["accepted"] and r["task"] == "regression")
        for name, rows in {**panel, "anchor": anchor}.items()
    }
    n = min(map(len, features.values()))
    results = {}
    for i, seed in enumerate(SEEDS):
        matched = {
            name: x[np.random.default_rng(seed).permutation(len(x))[:n]]
            for name, x in features.items()
        }
        a = matched["anchor"]
        scale = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
        tree = cKDTree(a / scale)
        radius = tree.query(a / scale, k=4)[0][:, 3]
        q = matrix(draws[i] for draws in tables.values()) / scale
        limit = radius[tree.query(q)[1]]
        for name, x in matched.items():
            b = x / scale
            dist, index = cKDTree(b).query(q)
            for table, err, hit in zip(tables, (q - b[index]) ** 2, dist <= limit, strict=True):
                item = results.setdefault(table, {}).setdefault(name, dict(hits=0, misses=[]))
                if hit:
                    item["hits"] += 1
                else:
                    item["misses"].append(err / err.sum())
    for group in results.values():
        for item in group.values():
            misses = item.pop("misses")
            if misses:
                item["mean_squared_distance_share_on_misses"] = dict(
                    zip(KEYS, np.mean(misses, axis=0).tolist(), strict=True)
                )
    return results


def run(root, cache, openml):
    name = json.loads((root / "review/decision.json").read_bytes())["fallback"]
    tables = {key: draws for task, key, draws in contexts(cache, openml) if task == "regression"}
    out = {}
    for seed in [36710, 36720, 36730, 36740]:
        anchor, panel = test_panel(root) if seed == 36740 else finalists(root, seed, [name])
        ref = json.loads((root / f"review/real-{seed}.json").read_bytes())[name]["regression"][
            "by_table"
        ]
        result = inspect(dict(best=panel[name], baseline=panel["native"]), anchor, tables)
        for t in tables:
            if {k: v["hits"] for k, v in result[t].items()} != ref[t]["hits"]:
                raise ValueError("hit counts differ from the frozen audit")
        out[seed] = result
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "openml", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    save(args.out, run(args.root, args.cache, args.openml))
