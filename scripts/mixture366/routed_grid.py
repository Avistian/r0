"""Cross task quotas and minimum shape reservations for exactly 1200 draws."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from allocation import FLOORS, matrix, measure, order
from confirm import digest
from core_share import role
from effective import validate
from joint_grid import rankings
from joint_rank import classification
from joint_validation import checked
from portfolio import ledger
from report import TASKS, summary
from robust_report import save
from wide_score import wide_order

GRID = list(product((6, 12, 24, 36), (3, 6, 9), (6, 12, 18), (6, 12, 18), range(272, 313, 8)))
NEIGHBORS = (4, 8, 12, 20, 32)


def quotas(n):
    return (n, 96, 576 - n), (504 - n, 0, n - 168)


def fill(parts, groups, fixed, targets):
    available = np.ones(len(groups), bool)
    available[list(fixed)] = False
    remain = np.asarray(targets) - np.bincount(groups[~available], minlength=3)
    if np.any(remain < 0):
        return None
    ids = [part[available[part]][:n] for n, part in zip(remain, parts, strict=True)]
    if any(len(part) != n for part, n in zip(ids, remain, strict=True)):
        return None
    return np.sort(np.concatenate([*ids, np.asarray(fixed, dtype=int)]))


def load(o, j):
    folder = o / f"route{j}"
    path = folder / "probe.jsonl"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if receipt["records"] != digest(path) or any(
        digest(o / f) != h for f, h in receipt["files"].items()
    ):
        raise ValueError("changed routed proposal")
    rows = list(ledger(path))
    validate(rows)
    counts = summary([dict(r, delivered=False) for r in rows])
    if (
        counts["attempts"] != 1200
        or counts["scored"] != 1200
        or counts["clf"] != 800
        or sum(role(r) != 2 for r in rows) != 720
    ):
        raise ValueError("incorrect proposal volume")
    return rows, counts


def rankings_for(pool, task, settings, groups):
    if task == TASKS[0]:
        labels = list(map(int, settings))
        for i, parts in rankings(pool, np.array(list(settings.values()))):
            yield labels[i], parts
    else:
        x = matrix(pool, False)
        for k in NEIGHBORS:
            rank = order(x, "relative", neighbors=k)
            yield k, [rank[groups[rank] == i] for i in range(3)]


def options(rows, task, settings, grid=GRID):
    pool = sorted(
        [r for r in rows if r["accepted"] and r["task"] == task], key=lambda r: r["address"]
    )
    lookup = {r["address"]: i for i, r in enumerate(pool)}
    groups = np.array([role(r) for r in pool])
    supplements = [
        wide_order(rows[1080:1140], task),
        *[
            [r for r in rows[1140:] if r["operation"] == op and r["task"] == task and r["accepted"]]
            for op in ("narrow", "masked", "tail")
        ],
    ]
    t = TASKS.index(task)
    fixed = {}
    for key in grid:
        selected = [
            lookup[r["address"]]
            for part, n in zip(supplements, key[:4], strict=True)
            for r in part[: n * (2 - t) // 3]
        ]
        if len(selected) == sum(key[:4]) * (2 - t) // 3:
            fixed[key] = selected
    choices = {}
    for label, parts in rankings_for(pool, task, settings, groups):
        for key, ids in fixed.items():
            result = fill(parts, groups, ids, quotas(key[4])[t])
            if result is not None:
                choices[(*key, label)] = result
    return pool, choices


def run(o, w, j):
    rows, counts = load(o, j)
    offsets, panels, _ = checked(o / f"bank{j}", w, j)
    settings = classification(o)
    folder = o / f"route-grid{j}"
    folder.mkdir()
    files = {}
    for task in TASKS:
        pool, choices = options(rows, task, settings)
        if not choices:
            raise ValueError("no feasible task policy")
        ids = np.stack(list(choices.values()))
        for seed, (a, b) in zip(offsets, panels, strict=True):
            target = [r for r in a if r["task"] == task and r["accepted"]]
            n = min(len(target), sum(r["task"] == task and r["accepted"] for r in b), ids.shape[1])
            x = measure(matrix(target, False), matrix(pool, False), ids, n, FLOORS)
            path = folder / f"{seed}-{task}.npz"
            np.savez_compressed(
                path,
                keys=np.array(list(choices)),
                primary=x[:, 0],
                lower=np.quantile(x, 0.1, axis=1),
            )
            files[path.name] = digest(path)
            print(
                j,
                seed,
                task,
                len(ids),
                float(np.minimum(x[:, 0], np.quantile(x, 0.1, axis=1)).max()),
                flush=True,
            )
    save(
        folder / "receipt.json",
        dict(
            files=files,
            counts=counts,
            settings=settings,
            source=digest(o / f"route{j}/receipt.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(12))
    args = p.parse_args()
    run(args.out, args.numeric, args.block)
