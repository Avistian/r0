"""Reallocate regression deliveries across mechanisms at a fixed proposal budget."""

import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import numpy as np
from breadth_screen import NEIGHBORS, PAIRS, controls, inclusive_neighbors, matrix, options, select
from diversity366 import FLOORS, order
from response import FAMILIES
from scipy.spatial import cKDTree
from scipy.stats import qmc


def allocations():
    # Bound analytic and latent quotas below scheduled counts. Never fill gaps by retrying.
    result = []
    for a, b, c, d, e, f in qmc.Sobol(6, scramble=True, seed=36940).random_base2(10):
        graph = 168 + int(34 * a)
        rest = [
            12 + int(51 * b),
            8 + int(27 * c),
            8 + int(21 * d),
            8 + int(35 * e),
            4 + int(10 * f),
        ]
        routing = 336 - graph - sum(rest)
        if 24 <= routing <= 142:
            result.append((graph, *rest[:3], routing, *rest[3:]))
        if len(result) == 128:
            return np.array(result)
    raise ValueError("insufficient allocations")


def choose(names, rank, quota):
    families = np.array(names)
    parts = [rank[families[rank] == f] for f in FAMILIES]
    if any(len(part) < max(q) for part, q in zip(parts, quota.T, strict=True)):
        raise ValueError("insufficient accepted pool")
    return np.sort(
        np.stack(
            [np.concatenate([part[:n] for part, n in zip(parts, q, strict=True)]) for q in quota]
        ),
        axis=1,
    )


def measure(x, y, index, n, floors):
    values = np.zeros((len(index), 20))
    for j in range(20):
        seed = 366 + j
        a = x[np.random.default_rng(seed).permutation(len(x))[:n]]
        scale = np.maximum(a.std(0), floors)
        radius = cKDTree(a / scale).query(a / scale, k=4)[0][:, 3]
        mask = np.zeros((len(y), n), dtype=np.uint8)
        for i, neighbors in enumerate(inclusive_neighbors(y / scale, a / scale, radius)):
            mask[neighbors, i] = 1
        packed = np.packbits(mask, axis=1)
        perm = np.random.default_rng(seed).permutation(index.shape[1])[:n]
        for start in range(0, len(index), 256):
            part = index[start : start + 256, perm]
            hits = np.bitwise_or.reduce(packed[part], axis=1)
            values[start : start + len(part), j] = np.unpackbits(hits, axis=1).sum(axis=1) / n
    return values


def variants(records, *, allocation_grid=allocations):
    pool = []
    refs = {}
    quota = allocation_grid()
    keys = []
    rankings = []
    for settings in options("regression"):
        rows = [select(c, *settings) for c in records]
        ok = sorted([r for r in rows if r["accepted"]], key=lambda r: r["address"])
        ids = []
        for r in ok:
            if id(r) not in refs:
                refs[id(r)] = len(pool)
                pool.append(r)
            ids.append(refs[id(r)])
        for k in NEIGHBORS:
            rank = order(matrix(ok, False), "relative", neighbors=k)
            selected = choose([r["family"] for r in ok], rank, quota)
            keys.extend([(*settings[1:], k, i) for i in range(-1, len(quota))])
            rankings.append(np.array(ids)[np.vstack([np.sort(rank[:336]), selected])])
    return pool, keys, np.vstack(rankings)


def run(job, *, allocation_grid=allocations):
    args, pair = job
    panels, controls_list = controls(
        args.root / "grid", args.prior, args.difficulty, args.frontier, pair
    )
    pool, keys, index = variants(
        [c for c in controls_list if c[0]["task"] == "regression"], allocation_grid=allocation_grid
    )
    tree = cKDTree(matrix(pool, True))
    nearby = tree.query_pairs(0.05, p=np.inf, output_type="ndarray")
    pairs = np.zeros(len(keys), dtype=int)
    for start in range(0, len(keys), 128):
        part = index[start : start + 128]
        included = np.zeros((len(part), len(pool)), dtype=bool)
        included[np.arange(len(part))[:, None], part] = True
        pairs[start : start + len(part)] = (
            included[:, nearby[:, 0]] & included[:, nearby[:, 1]]
        ).sum(axis=1)
    scores = np.array([r["scores"]["gbdt"] for r in pool])[index]
    hard = (scores < 0.15).sum(axis=1)
    useful = ((scores >= 0.02) & (scores <= 0.98)).sum(axis=1)
    for seed, (a, b, _) in zip(pair, panels, strict=True):
        anchor = [r for r in a if r["accepted"] and r["task"] == "regression"]
        n = min(len(anchor), sum(r["accepted"] and r["task"] == "regression" for r in b), 336)
        values = measure(matrix(anchor, False), matrix(pool, False), index, n, FLOORS)
        behavior = measure(matrix(anchor, True), matrix(pool, True), index, n, [0.01] * 4)
        with (args.out / f"{seed}.csv").open("x") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(
                [
                    "shape",
                    "noise",
                    "neighbors",
                    "quota",
                    "primary",
                    "lower",
                    "behavior",
                    "pairs",
                    "hard",
                    "useful",
                ]
            )
            for i, key in enumerate(keys):
                w.writerow(
                    [
                        *key,
                        values[i, 0],
                        np.quantile(values[i], 0.1),
                        np.median(behavior[i]),
                        pairs[i],
                        hard[i],
                        useful[i],
                    ]
                )
        print(seed, len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "difficulty", "frontier", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.out.mkdir()
    with (args.out / "quotas.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FAMILIES)
        writer.writerows(allocations())
    with mp.get_context("fork").Pool(3) as pool:
        pool.map(run, [(args, pair) for pair in PAIRS])
