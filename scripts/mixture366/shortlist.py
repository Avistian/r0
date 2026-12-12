"""Rescore proposals on discovery only, counting actual displaced and added rows."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from behavior import PROBES
from catalog import validate
from compare_catalog import CORE
from confirm import digest
from portfolio import ledger
from report import KEYS, TASKS, cost
from scipy.spatial import cKDTree
from weights import MASSES, MODES


def slots(base):
    for slot in range(12):
        ids = [i for i in range(slot, 1200, 12) if base[i]["family"] != CORE]
        if len(ids) != 48:
            raise ValueError("unexpected base")
        yield np.random.default_rng([36641, slot]).permutation(ids)


def blocks(inputs, seed):
    groups = {}
    for mode in MODES:
        validate(inputs[mode], seed)
        for row in inputs[mode]:
            key = (row["family"], mode, row["address"] // 576 + 1)
            group = groups.setdefault(key, {})
            group[row["address"] % 12] = dict(row, mode=mode)
    if len(groups) != 192 or any(len(g) != 12 for g in groups.values()):
        raise ValueError("incomplete stratum")
    return {k: [g[i] for i in range(12)] for k, g in groups.items()}


def assemble(base, groups, plan):
    mass = sum(w for _, _, w in plan)
    if mass not in MASSES or len(set(f for f, _, _ in plan)) != len(plan):
        raise ValueError("invalid portfolio")
    additions = []
    for f, m, w in plan:
        if w not in (1, 2):
            raise ValueError("invalid allocation")
        for i in range(1, w + 1):
            additions.append(groups[f, m, i])
    result = list(base)
    for slot, order in enumerate(slots(base)):
        for i, group in zip(order[:mass], additions, strict=True):
            r = group[slot]
            if any(r[k] != base[i][k] for k in ("width", "task")):
                raise ValueError("shape mismatch")
            result[i] = r
    return result


def signatures(anchor, groups):
    masks = {key: [] for key in groups}
    for keys in (KEYS, PROBES):
        for task in TASKS:

            def vector(rows, keys=keys, task=task):
                x = np.array(
                    [
                        [(r["features"] if keys == KEYS else r["scores"])[k] for k in keys]
                        for r in rows
                        if r["accepted"] and r["task"] == task
                    ]
                )
                return np.clip(x, -1, 1) if keys == PROBES else x

            a = vector(anchor)
            a_scale = np.maximum(
                a.std(0),
                [0.01] * 4 if keys == PROBES else [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001],
            )
            a = a / a_scale
            radius = cKDTree(a).query(a, k=4)[0][:, 3]
            for k, rows in groups.items():
                b = vector(rows)
                hit = 0
                if len(b):
                    inside = cKDTree(b / a_scale).query(a)[0] <= radius
                    hit = int.from_bytes(np.packbits(inside).tobytes(), "big")
                masks[k].append(hit)
    for key, rows in groups.items():
        clf = [r for r in rows if r["task"] == TASKS[0] and "scores" in r]
        yield (
            key,
            (
                *masks[key],
                sum(r["accepted"] for r in clf),
                sum(r["scores"]["gbdt"] < 0.02 for r in clf),
                sum("scores" not in r for r in rows),
                sum(map(cost, rows)),
            ),
        )


def score(job):
    mass, root, stats = job
    best = None
    seen = set()
    feasible = 0
    for part in ("trial", "extra"):
        for record in ledger(root / f"{part}{mass}.jsonl"):
            plan = sorted(map(tuple, record["weights"]))
            if tuple(plan) in seen:
                continue
            seen.add(tuple(plan))
            a, b, c, d, p, w, e, t = stats[mass]
            for family, mode, weight in plan:
                for block in range(1, weight + 1):
                    x, y, u, v, passed, weak, err, seconds = stats[family, mode, block]
                    a |= x
                    b |= y
                    c |= u
                    d |= v
                    p += passed
                    w += weak
                    e += err
                    t += seconds
            loss = max(0, 720 - p) + max(0, w + e - 24)
            feasible += int(loss == 0)
            hits = [m.bit_count() for m in (a, b, c, d)]
            value = sum(hits) - w - 2 * e - 0.05 * t
            key = (-loss, value)
            if best is None or key > best[0]:
                best = key, dict(weights=plan, hits=hits, passes=p, weak=w, errors=e, worker_s=t)
    return dict(unique=len(seen), feasible=feasible, **best[1])


def freeze(original, hard, prior, root):
    pick = json.loads((root / "weights.json").read_bytes())
    for name, file in (
        ("control", original),
        ("argmax", hard),
        ("base", prior / "diverse.jsonl"),
        ("anchor", prior / "anchor.jsonl"),
    ):
        if digest(file) != pick["frozen"][name]:
            raise ValueError("discovery bank changed")
    base = sorted(ledger(prior / "diverse.jsonl"), key=lambda r: r["address"])
    groups = blocks({"argmax": ledger(hard), "source": ledger(original)}, 366)
    for mass in MASSES:
        omit = {i for ids in slots(base) for i in ids[:mass]}
        groups[mass] = [r for i, r in enumerate(base) if i not in omit]
    stats = dict(signatures(ledger(prior / "anchor.jsonl"), groups))
    with mp.get_context("fork").Pool(4) as pool:
        for mass, winner in zip(
            MASSES, pool.map(score, [(m, root, stats) for m in MASSES]), strict=True
        ):
            pick[f"balanced{mass}"] = winner
    pick["files"] = {p.name: digest(p) for p in sorted(root.glob("*.jsonl"))}
    with (root / "shortlist.json").open("x") as f:
        print(json.dumps(pick, indent=1), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "hard", "prior", "root"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    freeze(args.original, args.hard, args.prior, args.root)
