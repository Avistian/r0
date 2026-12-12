"""Cross context-based graph retention, feature changes, response noise and inventory size."""

import argparse
import csv
import json
import multiprocessing as mp
from itertools import product
from pathlib import Path

import numpy as np
from behavior import PROBES
from confirm import digest
from difficulty_search import compose, load
from diversity366 import KEYS, PAIRS, RECIPES, TASKS, banks, order
from frontier_panels import retained, variations
from portfolio import ledger
from robust_report import save
from scipy.spatial import cKDTree

SIZES = (1008, 1080, 1152, 1224, 1296, 1440)
THRESHOLDS = (0, 5, 10, 20, 35, 55, 75, 200)
SHAPES = (0, 1, 2, 4, 5)
NEIGHBORS = (4, 12, 32)
TEST = {36840: 69648, 36850: 73248, 36860: 76848, 36870: 80448}


def options(task):
    return product(
        THRESHOLDS if task == TASKS[0] else (200,),
        SHAPES,
        (0, 50) if task == TASKS[0] else (0, 25, 50, 75, 100),
    )


def controls(root, prior, difficulty, frontier, pair):
    panels = banks(prior, frontier, pair, RECIPES[1])
    controls = []
    for seed, (_, _, base) in zip(pair, panels, strict=True):
        folder = root / "context"
        file = folder / f"{seed}.jsonl"
        if digest(file) != json.loads((folder / "hashes.json").read_bytes())[file.name]:
            raise ValueError("changed native responses")
        graph = {r["row"]["address"]: r for r in ledger(file)}
        if len(graph) != 416:
            raise ValueError("unexpected context count")
        _, _, pools = load(difficulty, prior, seed)
        old = compose(pools, "0000000")
        noisy = compose(pools, "1111111")
        crossed = retained(difficulty / "crossed", seed)
        arms = variations(old, crossed, retained(difficulty / "visible", seed))
        for j, r in enumerate(base):
            i = r["address"]
            native = graph.get(i)
            if bool(native) != (r["family"] == "graph-augmented" and bool(i % 3)):
                raise ValueError("unmatched graph")
            candidates = [a[j] for a in arms]
            if any(
                (row["address"], row["family"], row["sha256"]) != (i, r["family"], r["sha256"])
                for row in [*candidates, noisy[j], *([native["row"]] if native else [])]
            ):
                raise ValueError("unpaired input")
            u = np.random.default_rng([36832, i]).random() * 100
            controls.append((r, native, candidates, noisy[j], u))
    return panels, controls


def select(control, threshold, shape, noise):
    base, native, arms, noisy, u = control
    if native:
        return native["row"] if native["signal"] >= threshold / 100 else base
    if base["family"] in ("graph-augmented", "factor"):
        return base
    if arms[shape]["identity"] != arms[0]["identity"]:
        return arms[shape]
    return noisy if u < noise else base


def matrix(rows, behavior):
    if behavior:
        return np.clip([[r["scores"][k] for k in PROBES] for r in rows], -1, 1)
    return np.array([[r["features"][k] for k in KEYS] for r in rows])


def inclusive_neighbors(pool, points, radius):
    # Compare distances exactly as the scalar nearest-neighbor oracle does.
    # A squared-radius ball query can lose points on the inclusive boundary.
    tree = cKDTree(pool)
    result = [None] * len(points)
    pending = np.arange(len(points))
    k = 8
    while pending.size:
        distances, ids = tree.query(points[pending], k=k)
        inside = distances <= radius[pending, None]
        for j in np.flatnonzero(~inside[:, -1]):
            result[pending[j]] = ids[j, inside[j]]
        pending = pending[inside[:, -1]]
        k *= 2
    return result


def score(anchor, pool, index, n, behavior):
    x = matrix(anchor, behavior)
    y = matrix(pool, behavior)
    floors = [0.01] * 4 if behavior else [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001]
    addresses = np.array([r["address"] for r in pool])
    ordered = []
    for size in SIZES:
        prefix = index[:, : index.shape[1] * size // max(SIZES)]
        ordered.append(np.take_along_axis(prefix, addresses[prefix].argsort(axis=1), axis=1))
    values = np.zeros((len(index), len(SIZES), 20))
    for j in range(20):
        seed = 366 + j
        a = x[np.random.default_rng(seed).permutation(len(x))[:n]]
        scale = np.maximum(a.std(0), floors)
        tree = cKDTree(a / scale)
        radius = tree.query(a / scale, k=4)[0][:, 3]
        neighbors = inclusive_neighbors(y / scale, a / scale, radius)
        bits = np.zeros((len(pool), n), dtype=np.uint8)
        for i, ids in enumerate(neighbors):
            bits[ids, i] = 1
        packed = np.packbits(bits, axis=1)
        for z, size in enumerate(SIZES):
            length = index.shape[1] * size // max(SIZES)
            rows = ordered[z][:, np.random.default_rng(seed).permutation(length)[:n]]
            mask = np.bitwise_or.reduce(packed[rows], axis=1)
            values[:, z, j] = np.unpackbits(mask, axis=1).sum(axis=1) / n
    return values


def run(job):
    root, prior, difficulty, frontier, pair, task = job
    panels, all_rows = controls(root, prior, difficulty, frontier, pair)
    records = [c for c in all_rows if c[0]["task"] == task]
    native_ids = {id(c[1]["row"]) for c in records if c[1]}
    pool = []
    refs = {}
    rankings = []
    counts = []
    for setting in options(task):
        rows = [select(c, *setting) for c in records]
        ok = [r for r in rows if r["accepted"]]
        weak = sum(r["scores"]["gbdt"] < 0.02 for r in rows) if task == TASKS[0] else 0
        ids = []
        for r in ok:
            if id(r) not in refs:
                refs[id(r)] = len(pool)
                pool.append(r)
            ids.append(refs[id(r)])
        x = matrix(ok, False)
        for k in NEIGHBORS:
            ranked = order(x, "relative", neighbors=k)
            rankings.append(np.asarray(ids)[ranked[: max(SIZES) * len(records) // 2400]])
            counts.append([*setting, k, len(ok), weak])
    index = np.stack(rankings)
    for seed, (a, b, _) in zip(pair, panels, strict=True):
        anchor = [r for r in a if r["accepted"] and r["task"] == task]
        n = min(len(anchor), sum(r["accepted"] and r["task"] == task for r in b))
        values = [score(anchor, pool, index, n, mode) for mode in (False, True)]
        file = root / f"{seed}-{task}.csv"
        with file.open("x") as stream:
            out = csv.writer(stream, lineterminator="\n")
            out.writerow(
                [
                    "threshold",
                    "shape",
                    "noise",
                    "neighbors",
                    "accepted",
                    "weak",
                    "size",
                    "primary",
                    "q10",
                    "behavior",
                    "narrow",
                    "masked",
                    "native",
                ]
            )
            for i, rec in enumerate(counts):
                for j, size in enumerate(SIZES):
                    selected = [pool[t] for t in index[i, : size * len(records) // 2400]]
                    out.writerow(
                        [
                            *rec,
                            size,
                            values[0][i, j, 0],
                            np.quantile(values[0][i, j], 0.1),
                            np.median(values[1][i, j]),
                            sum(r["features"]["width"] <= 4 for r in selected),
                            sum(r["features"]["missing"] > 0 for r in selected),
                            sum(
                                r["family"] == "graph-augmented"
                                and r["address"] % 3 != 0
                                and id(r) in native_ids
                                for r in selected
                            ),
                        ]
                    )
        print(seed, task, len(counts) * len(SIZES), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    with mp.get_context("fork").Pool(5) as pool:
        pool.map(
            run,
            [
                (args.root, args.prior, args.difficulty, args.frontier, pair, task)
                for pair in PAIRS
                for task in TASKS
            ],
        )
    save(args.root / "screen.json", {p.name: digest(p) for p in args.root.glob("36*-*.csv")})
