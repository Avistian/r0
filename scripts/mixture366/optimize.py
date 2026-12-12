"""Explore 8,192 weight and response combinations on synthetic discovery data alone."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from report import KEYS, LIMITS, TASKS, summary
from response import FAMILIES, SETTINGS
from scipy.spatial import cKDTree
from screen import schedule

CHOICES = [(f, k) for f in FAMILIES for k in range(len(SETTINGS))]


def features(rows):
    return np.array([[r["features"][k] for k in KEYS] for r in rows])


def prepare(anchor, groups, task, seed):
    # Discovery proxy with equal synthetic counts. Final audit uses actual accepted shares.
    rng = np.random.default_rng(seed)
    n = 2 if task == TASKS[0] else 1
    target = [r for r in anchor if r["accepted"] and r["task"] == task]
    a = features(target)[rng.permutation(len(target))[: 100 * n]]
    scale = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
    a = a / scale
    tree = cKDTree(a)
    radius = tree.query(a, k=4)[0][:, 3]
    samples = []
    for group in groups:
        rows = [r for r in group if r["accepted"] and r["task"] == task]
        rows = [rows[i] for i in rng.permutation(len(rows))]
        b = features(rows) / scale
        dist, j = tree.query(b)
        learnable = np.array([0.02 <= r["scores"]["gbdt"] <= 0.98 for r in rows])
        # Each prefix stores the anchors hit by at least one sampled table.
        masks = []
        mask = 0
        for hits in cKDTree(b).query_ball_tree(tree, max(radius)):
            masks.append(hits)
        union = [0]
        for x, hits in zip(b, masks, strict=True):
            for h in hits:
                if np.linalg.norm(x - a[h]) <= radius[h]:
                    mask |= 1 << h
            union.append(mask)
        samples.append((union, np.r_[0, np.cumsum((dist > radius[j]) & learnable)]))

    def evaluate(indices, weights):
        hit = outside = 0
        for idx, w in zip(indices, weights, strict=True):
            union, counts = samples[idx]
            hit |= union[n * w]
            outside += int(counts[n * w])
        return hit.bit_count() / (100 * n), outside / (100 * n)

    return evaluate


def optimize(discovery, anchor, out, narrowed=False):
    out.mkdir(parents=True)
    data = list(map(json.loads, discovery.read_text().splitlines()))
    if [(r["address"], r["family"], r["setting"]) for r in data] != list(schedule("discovery")):
        raise ValueError("incomplete or reordered discovery panel")
    anchor_rows = list(map(json.loads, anchor.read_text().splitlines()))
    if [r["index"] for r in anchor_rows] != list(range(2400, 3600)):
        raise ValueError("wrong discovery anchor")
    groups = [[r for r in data if (r["family"], r["setting"]) == key] for key in CHOICES]
    metrics = [summary(g) for g in groups]
    (out / "families.json").write_text(
        json.dumps({f"{f}/{k}": s for (f, k), s in zip(CHOICES, metrics, strict=True)}, indent=1)
        + "\n"
    )
    panels = [[prepare(anchor_rows, groups, task, 36610 + i) for i in range(6)] for task in TASKS]
    rng = np.random.default_rng(36621 if narrowed else 36620)
    for profile in ("compact", "diverse"):
        candidates = []
        with (out / f"{profile}.jsonl").open("x") as f:
            for _ in range(4096):
                core = 0 if profile == "compact" else int(rng.integers(50, 61))
                weights = [
                    core,
                    *(3 + rng.multinomial(82 - core, rng.dirichlet(np.full(6, 3.0)))).tolist(),
                ]
                indices = [3 * i + int(rng.integers(3)) for i in range(7)]
                if narrowed:
                    if profile == "compact":
                        core = int(rng.integers(15, 26))
                    factor = int(rng.integers(1, 4))
                    weights = [
                        core,
                        *(
                            3 + rng.multinomial(85 - core - factor, rng.dirichlet(np.full(5, 3.0)))
                        ).tolist(),
                        factor,
                    ]
                    # Keep the strongest native branch. Only one supplemental family gets
                    # the intermediate setting. All others use the lowest masking rate.
                    indices = [0, 5, 8, 11, 14, 17, 20]
                    indices[int(rng.integers(1, 7))] -= 1
                estimates = np.array([[fn(indices, weights) for fn in panel] for panel in panels])
                clf, reg = estimates[:, :, 0].mean(axis=1)
                outside = estimates[:, :, 1].mean()
                selected = [metrics[i] for i in indices]

                def rate(key, selected=selected, weights=weights):
                    return (
                        sum(w * s[key] / s["clf"] for w, s in zip(weights, selected, strict=True))
                        / 100
                    )

                et, weak = rate("clf_pass"), rate("weak")
                cost = (
                    sum(
                        w * s["worker_s"] / s["attempts"]
                        for w, s in zip(weights, selected, strict=True)
                    )
                    / 100
                )
                deficit = (
                    max(0, LIMITS["classification"] - clf)
                    + max(0, LIMITS["regression"] - reg)
                    + max(0, LIMITS["pass_rate"] - et)
                    + max(0, weak - LIMITS["weak"])
                )
                record = dict(
                    weights=[[*CHOICES[i], w] for i, w in zip(indices, weights, strict=True) if w],
                    clf=clf,
                    reg=reg,
                    et=et,
                    weak=weak,
                    outside=outside,
                    cost=cost,
                    deficit=deficit,
                )
                candidates.append(record)
                print(json.dumps(record), file=f)
        # Prefer joint feasibility, then support margin, learnable novelty and lower cost.
        best = max(
            candidates,
            key=lambda r: (
                -r["deficit"],
                min(r["clf"] - 0.85, r["reg"] - 0.80) + 0.25 * r["outside"] - 0.05 * r["cost"],
            ),
        )
        plan = dict(
            profile=profile,
            offset=3600 if narrowed else 0,
            weights=best["weights"],
            estimate=best,
            feasible=sum(int(r["deficit"] == 0) for r in candidates),
            trials=len(candidates),
            settings=SETTINGS,
            discovery_sha256=hashlib.sha256(discovery.read_bytes()).hexdigest(),
        )
        (out / f"{profile}.json").write_text(json.dumps(plan, indent=1) + "\n")
        print(profile, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("discovery", type=Path)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--narrowed", action="store_true")
    args = parser.parse_args()
    optimize(args.discovery, args.anchor, args.out, args.narrowed)
