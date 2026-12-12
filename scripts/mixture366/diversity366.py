"""Screen bounded, feature-only thinning on paired synthetic proposal banks."""

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
from confirm import digest
from difficulty_draw import DISCOVERY, FRESH
from frontier_panels import PANELS
from report import KEYS, TASKS, summary, support
from robust_report import save
from robust_search import compose, load
from scipy.spatial.distance import cdist

RECIPES = ("none/2212110", "none/2111112")
PAIRS = tuple(zip(PANELS[::2], PANELS[1::2], strict=True))
SIZES = (1008, 1200, 1440, 1680, 1920)
MEDOIDS = ("cover3", "cover8", "cover20", "medoid", "relative")
METHODS = ("random", "farthest", "uniform", "local", "balanced", "density") + MEDOIDS
FLOORS = [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001]


def order(features, method, *, neighbors=12):
    """Select without consulting the reference, scores, labels or query features."""
    n = len(features)
    if method == "random":
        return np.random.default_rng(36801).permutation(n)
    x = features / np.maximum(features.std(0), FLOORS)
    dist = cdist(x, x, "sqeuclidean")
    radius = np.maximum(np.partition(dist, neighbors, axis=1)[:, neighbors], 1e-10)
    if method in MEDOIDS:
        # Cover the candidate population itself. No separate reference enters.
        if method.startswith("cover"):
            k = int(method[5:])
            thresholds = np.partition(dist, k, axis=1)[:, k]
            kernel = (dist <= thresholds[:, None]).astype(float)
        else:
            width = radius if method == "relative" else np.full(n, np.median(radius))
            kernel = np.exp(-dist / width[:, None])
            kernel[kernel < 0.001] = 0
        best = np.zeros(n)
        gain = kernel.sum(axis=0)
        ids = []
        for _ in range(n):
            i = int(np.argmax(gain))
            if gain[i] < 1e-8:
                break
            ids.append(i)
            changed = np.flatnonzero(kernel[:, i] > best)
            block = kernel[changed]
            old = best[changed, None]
            best[changed] = kernel[changed, i]
            gain -= (np.maximum(block - old, 0) - np.maximum(block - best[changed, None], 0)).sum(
                axis=0
            )
            gain[i] = -np.inf
        remaining = np.setdiff1d(np.arange(n), ids)
        return np.concatenate(
            [np.asarray(ids, dtype=int), np.random.default_rng(36801).permutation(remaining)]
        )
    if method == "farthest":
        d = np.full(n, np.inf)
        ids = []
        for _ in range(n):
            i = int(np.argmax(d))
            ids.append(i)
            np.minimum(d, dist[i], out=d)
            d[i] = -1
        return np.asarray(ids)
    if method == "uniform":
        kernel = np.exp(-dist / np.median(radius))
    elif method in ("local", "balanced", "density"):
        power = {"local": 1.0, "balanced": 0.5, "density": 1.5}[method]
        scale = np.median(radius) * (radius / np.median(radius)) ** power
        kernel = np.exp(-dist / np.sqrt(np.outer(scale, scale)))
    else:
        raise ValueError(method)
    # Remove the point with most remaining near-neighbors, then update the mass.
    mass = kernel.sum(axis=1)
    removed = []
    for _ in range(n):
        i = int(np.argmax(mass))
        removed.append(i)
        mass -= kernel[i]
        mass[i] = -np.inf
    return np.asarray(removed[::-1])


def selections(rows, method):
    choices = []
    for task in TASKS:
        ids = [i for i, r in enumerate(rows) if r["accepted"] and r["task"] == task]
        x = np.array([[rows[i]["features"][k] for k in KEYS] for i in ids])
        idx = order(x, method)
        if sorted(idx) != list(range(len(ids))):
            raise ValueError("invalid ranking")
        choices.append(np.asarray(ids)[idx])
    for n in SIZES:
        selected = sorted([*choices[0][: 2 * n // 3], *choices[1][: n // 3]])
        if len(selected) != n:
            raise ValueError("insufficient inventory")
        yield n, [rows[i] for i in selected]


def banks(prior, frontier, pair, recipe):
    panels = []
    for seed in pair:
        root = (
            frontier / "extended" if seed in FRESH else prior / "next" if seed == 36740 else prior
        )
        a, b, v = load(root, seed, {**DISCOVERY, **FRESH})
        panels.append((a, b, compose(v, recipe)))
    return panels


def evaluate(job):
    prior, frontier, out, pair, recipe = job
    panels = banks(prior, frontier, pair, recipe)
    raw = [r for _, _, rows in panels for r in rows]
    if len(set(r["address"] for r in raw)) != 2400:
        raise ValueError("repeated address")
    profiles = {f"{m}/{n}": v for m in METHODS for n, v in selections(raw, m)}
    result = {}
    for seed, (a, b, base) in zip(pair, panels, strict=True):
        group = dict(native=b, base=base, **profiles)
        reps = [support(group, a, {}, True, seed=k) for k in range(366, 386)]
        result[seed] = {}
        for name in group:
            data = np.array([[p[name][t]["coverage"] for t in TASKS] for p in reps])
            result[seed][name] = [
                data[0].tolist(),
                np.quantile(data, 0.1, axis=0).tolist(),
                data.mean(0).tolist(),
            ]
    path = out / f"{pair[0]}-{recipe.split('/')[1]}.json"
    save(path, dict(counts=[summary(rows) for _, _, rows in panels], scores=result))
    print(path, flush=True)
    return path, result


def run(prior, frontier, out):
    out.mkdir()
    jobs = [(prior, frontier, out, pair, recipe) for pair in PAIRS for recipe in RECIPES]
    with mp.get_context("fork").Pool(4) as workers:
        found = workers.map(evaluate, jobs)
    rankings = {}
    for j, recipe in enumerate(RECIPES):
        panels = [p for _, data in found[j :: len(RECIPES)] for p in data.values()]
        for name in panels[0]:
            data = np.array([p[name] for p in panels])
            margins = (data - [0.85, 0.80]).min(axis=(0, 2))
            rankings[recipe + "/" + name] = dict(
                minimum=data.min(axis=0).tolist(),
                passes=int(np.sum((data[:, 0] >= [0.85, 0.80]).all(axis=1))),
                margin=margins.tolist(),
            )
    names = [k for k in rankings if k.split("/")[2] in METHODS]
    leader = max(names, key=lambda k: min(rankings[k]["margin"][:2]))
    save(
        out / "ranking.json",
        dict(leader=leader, rankings=rankings, hashes={p.name: digest(p) for p, _ in found}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "frontier", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    run(args.prior, args.frontier, args.out)
