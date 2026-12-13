"""Cross all frozen classifier choices with each feasible shape rule."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from allocation import FLOORS, matrix, measure
from core_share import role
from effective import write_csv
from joint_grid import rankings
from joint_rank import classification
from shape_screen import bank, candidates


def reserve(parts, roles, extra):
    remaining = np.array([280, 96, 296]) - np.bincount(roles[extra], minlength=3)
    if any(n < 0 or n > len(part) for n, part in zip(remaining, parts, strict=True)):
        raise ValueError("infeasible role quota")
    return np.sort(
        np.concatenate([*(part[:n] for part, n in zip(parts, remaining, strict=True)), extra])
    )


def selection(o, w, j, *, inventory=None):
    offsets, panels, base, wide, shape = bank(o, w, j) if inventory is None else inventory
    regular = sorted(
        [r for r in base if r["accepted"] and r["task"] == "classification"],
        key=lambda r: r["address"],
    )
    pool = regular + [r for r in wide + shape if r["accepted"] and r["task"] == "classification"]
    lookup = {r["address"]: i for i, r in enumerate(pool)}
    roles = np.array([role(r) for r in pool])
    choices = dict(candidates(base, wide, shape))
    original = np.array(
        [
            [lookup[r["address"]] for r in rows if r["task"] == "classification"]
            for rows in choices.values()
        ]
    )
    fixed = [ids[ids >= len(regular)] for ids in original]
    settings = classification(o)
    if settings != json.loads((o / "clf.json").read_bytes()):
        raise ValueError("changed settings")
    keys = list(settings)
    by_policy = {}
    for i, parts in rankings(regular, np.array(list(settings.values()))):
        by_policy[keys[i]] = np.stack([reserve(parts, roles, ids) for ids in fixed])
    if not np.array_equal(by_policy["0"], original):
        raise ValueError("control addresses changed")
    return offsets, panels, pool, choices, by_policy


def run(o, w, j):
    offsets, panels, pool, choices, by_policy = selection(o, w, j)
    folder = o / f"weights{j}"
    folder.mkdir()
    ids = np.vstack(list(by_policy.values()))
    for seed, (a, b) in zip(offsets, panels, strict=True):
        target = [r for r in a if r["task"] == "classification" and r["accepted"]]
        n = min(len(target), sum(r["accepted"] and r["task"] == "classification" for r in b), 672)
        x = measure(matrix(target, False), matrix(pool, False), ids, n, FLOORS)
        y = measure(matrix(target, True), matrix(pool, True), ids, n, [0.01] * 4)
        scores = np.column_stack([x[:, 0], np.quantile(x, 0.1, axis=1), np.median(y, axis=1)])
        with (o / f"cross{j}/{seed}.csv").open() as h:
            reg = list(csv.DictReader(h))
        rows = []
        for i, policy in enumerate(by_policy):
            for m, (key, base) in enumerate(zip(choices, reg, strict=True)):
                if key != tuple(int(base[k]) for k in ("wide", "narrow", "masked", "tail")):
                    raise ValueError("shape keys changed")
                fields = ["classification", "classification_q10", "classification_probe"]
                row = scores[i * len(choices) + m]
                if policy == "0" and not np.allclose(
                    row, [float(base[k]) for k in fields], rtol=0, atol=1e-10
                ):
                    raise ValueError("control score mismatch")
                rows.append(dict(base, policy=policy) | dict(zip(fields, row, strict=True)))
        write_csv(folder / f"{seed}.csv", rows)
        print(j, seed, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12))
    args = p.parse_args()
    run(args.out, args.numeric, args.block)
