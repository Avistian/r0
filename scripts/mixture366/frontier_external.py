"""Audit feature-row hits and seven metadata slices on every retained common-panel policy."""

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from arena366 import bucket
from confirm import digest
from extra_real import SEEDS, contexts
from frontier_panels import PANELS, matrices
from frontier_synthetic import aligned
from open_profiles import cell, metadata
from report import KEYS, TASKS
from robust_control import SOURCE
from scipy.spatial import cKDTree


def targets(panels, task, arena):
    groups = ["OpenML", "CC18", "BeyondArena"] if task == TASKS[0] else ["OpenML", "BeyondArena"]
    profiles = [
        [(cell(w, m), 0) for t, _, w, m, _ in panels[g].values() if t == task] for g in groups
    ]
    profiles.append(
        [
            (bucket(r["predictors"], r["classes"]), 1)
            for r in arena
            if (r["classes"] == 0) == (task == TASKS[1])
        ]
    )
    keys = sorted({k for p in profiles for k in p})
    weight = np.array([[p.count(k) for p in profiles] for k in keys] + [[0] * len(profiles)])
    return groups + ["TabArena"], {k: i for i, k in enumerate(keys)}, weight


def descriptors(rows):
    return np.array([[r[k] for k in KEYS] for r in rows])


def real_bits(anchor, records, size, tables):
    a = descriptors(r["features"] for r in anchor)
    tree_values = descriptors(r.get("features", anchor[0]["features"]) for r in records)
    codes = np.zeros((len(SEEDS), len(records)), dtype=np.uint16)
    for i, seed in enumerate(SEEDS):
        matched = a[np.random.default_rng(seed).permutation(len(a))[:size]]
        scale = np.maximum(matched.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
        tree = cKDTree(matched / scale)
        radius = tree.query(matched / scale, k=4)[0][:, 3]
        x = descriptors(draws[i] for draws in tables) / scale
        limit = radius[tree.query(x)[1]]
        for j, ids in enumerate(cKDTree(tree_values / scale).query_ball_point(x, limit)):
            codes[i, ids] |= 1 << j
    return codes


def measure(task, anchor, pool, index, panels, arena, tables):
    a, size, groups = aligned(anchor, pool, index, task)
    meta_size = next(x.shape[1] for ids, x in groups if 0 in ids)
    labels, keys, weight = targets(panels, task, arena)
    features = []
    for r in pool:
        f = r.get("features", anchor[0]["features"])
        features.append(
            [
                keys.get((cell(f["width"], f["missing"]), 0), len(keys)),
                keys.get((bucket(f["width"], r["classes"]), 1), len(keys)),
            ]
        )
    features = np.asarray(features, dtype=np.int32)
    bits = real_bits(a, pool, size, tables)
    pop = np.array([i.bit_count() for i in range(1 << len(tables))])
    total = np.zeros((len(index), len(labels) + 1), dtype=np.int64)
    for ids, rows in groups:
        if rows.shape[1] < meta_size:
            raise ValueError("metadata sample size changed")
        perms = np.stack([np.random.default_rng(seed).permutation(rows.shape[1]) for seed in SEEDS])
        for start in range(0, len(ids), 160):
            stop = start + 160
            group = ids[start:stop]
            part = rows[start:stop]
            offsets = (np.arange(len(part)) * len(weight)).astype(np.int32)[:, None]
            freq = np.zeros((len(part), len(weight)), dtype=np.int32)
            for i, order in enumerate(perms):
                selected = part[:, order[:meta_size]]
                for mapping in features.T:
                    slots = mapping[selected] + offsets
                    counts = np.bincount(slots.ravel(), minlength=freq.size).reshape(freq.shape)
                    freq += counts >= 5
                hits = np.bitwise_or.reduce(bits[i, selected[:, :size]], axis=1)
                total[group, -1] += pop[hits]
            total[group, :-1] = freq @ weight
    return [f"{g}_{task}" for g in [*labels, "rows"]], total


def run(job):
    root, prior, out, seed, panels, arena, tables = job
    anchor, names, pool, index = matrices(root, prior, seed)
    data = [measure(t, anchor, pool, index, panels, arena, tables[t]) for t in TASKS]
    with (out / f"external-{seed}.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["recipe", *data[0][0], *data[1][0]])
        for name, row in zip(names, np.column_stack([d[1] for d in data]), strict=True):
            writer.writerow([name, *row])
    print(seed, len(names), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--extension", action="store_true")
    args = p.parse_args()
    seeds = PANELS[4:] if args.extension else PANELS
    desc = SOURCE.parent / "robust/tabarena.csv"
    files = {f.name: digest(f) for f in [desc, *args.paths]}
    if files != json.loads((args.root / "profiles.json").read_bytes())["files"]:
        raise ValueError("unexpected descriptors")
    with desc.open() as f:
        arena = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    tables = {t: [] for t in TASKS}
    for task, _, draws in contexts(args.cache, args.openml):
        tables[task].append(draws)
    if list(map(len, tables.values())) != [14, 3]:
        raise ValueError("unexpected table count")
    panels = metadata(args.paths)
    with mp.get_context("fork").Pool(4) as workers:
        workers.map(
            run, [(args.root, args.prior, args.out, s, panels, arena, tables) for s in seeds]
        )
