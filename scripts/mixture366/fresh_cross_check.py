"""Recount all fresh cross-cell coverage measurements from retained synthetic vectors."""

import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=64)
def anchor(y, j, p, task, n):
    keys = ("width", "rank", "categorical", "unique", "missing", "tail", "skew", "corr")
    path = y / "audit" / j / f"panel{2 * int(p)}.jsonl"
    docs = [json.loads(line) for line in path.read_text().splitlines()]
    x = np.array(
        [
            [r["features"][k] for k in keys]
            for r in docs
            if r["accepted"] and r["classification"] == (task == "cla")
        ]
    )
    result = []
    for seed in range(366, 386):
        a = x[np.random.default_rng(seed).permutation(len(x))[:n]]
        scale = np.maximum(a.std(axis=0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
        z = a / scale
        radius = cKDTree(z).query(z, k=4)[0][:, -1]
        result.append((z, radius, scale))
    return result


def verify(job):
    y, out, i = job
    by_panel = {
        (r["block"], r["panel"]): r
        for r in rows(y / "measurements.csv")
        if r["policy"] == "original"
    }
    entries = rows(out / f"pairings-{i}.csv")
    books = rows(out / "cross-blocks.csv")
    verified = 0
    for book in books:
        name = book["cohort"], book["block"], book["arm"]
        if int(name[1]) - {"fresh": 70, "extension": 48, "historical": 32}[name[0]] != i:
            continue
        subset = [r for r in entries if (r["cohort"], r["block"], r["arm"]) == name]
        if len(subset) != 32 or {(r["reference"], r["panel"]) for r in subset} != by_panel.keys():
            raise ValueError("unmatched comparisons")
        with np.load(out / ("-".join(name) + ".npz"), allow_pickle=False) as data:
            ids = data["ids"].tolist()
            if (
                len(set(ids)) != 1008
                or hashlib.sha256(json.dumps(ids).encode()).hexdigest() != book["identities_sha256"]
            ):
                raise ValueError("changed selection")
            misses = []
            for r in subset:
                j, p = r["reference"], r["panel"]
                ok = True
                for task, floor in (("cla", 0.85), ("reg", 0.8)):
                    b = data[task]
                    n = int(by_panel[j, p][task + "_n"])
                    hits = []
                    for seed, (a, radius, scale) in enumerate(anchor(y, j, p, task, n), 366):
                        z = b[np.random.default_rng(seed).permutation(len(b))[:n]] / scale
                        hits.append(float(np.mean(cKDTree(z).query(a)[0] <= radius)))
                    q = float(np.quantile(hits, 0.1))
                    if (hits[0], q) != (float(r[task]), float(r[task + "_q10"])):
                        raise ValueError(("changed coverage", name, j, p, task))
                    ok = ok and min(hits[0], q) >= floor
                if not ok:
                    misses.append(f"{j}/{p}")
                verified += 1
            if (32 - len(misses), " ".join(misses)) != (int(book["passes"]), book["misses"]):
                raise ValueError("changed block result")
    if len(entries) != verified or verified != 27 * 32:
        raise ValueError("incomplete schedule list")
    return verified


if __name__ == "__main__":
    y, out = map(Path, sys.argv[1:3])
    with ProcessPoolExecutor(max_workers=int(sys.argv[3])) as pool:
        print(sum(pool.map(verify, [(y, out, i) for i in range(16)])))
