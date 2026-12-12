"""Generate one balanced-width inventory using preassigned source addresses."""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from class_audit import verified
from confirm import digest
from core_share import role
from effective import validate
from exposure import GRID, options
from joint_validation import checked, partition
from portfolio import ledger
from report import TASKS
from response import native
from robust_draws import curved
from robust_report import save
from routed_draw import assign, quality
from screen import observation

from r0.modules.generation import TrainingMixture

__all__ = ["GRID", "options", "inventory", "draw_ids"]


def draw_ids(j):
    starts = [offset + 6000 for offset in partition(j)[1].values()]
    ids = [i for start in starts for i in range(start, start + 1200)]
    chosen = []
    for t, target in enumerate((198, 90)):
        group = [i for i in ids if (i % 3 == 0) == bool(t)]
        rng = np.random.default_rng([37208 + t, j])
        order = rng.permutation(group)
        for width in range(4):
            chosen.extend(order[order % 4 == width][:target].tolist())
    return sorted(chosen)


def supplements(o, j):
    wide = verified(o, j, ledger(o / f"wide{j}/probe.jsonl"))[:24]
    folder = o / f"shape{j}"
    path = folder / "probe.jsonl"
    if digest(path) != json.loads((folder / "receipt.json").read_bytes())["records"]:
        raise ValueError("changed supplement")
    shape = ledger(path)[:24]
    return wide, shape


def load(o, j):
    folder = o / f"balanced{j}"
    path = folder / "probe.jsonl"
    if digest(path) != json.loads((folder / "receipt.json").read_bytes())["records"]:
        raise ValueError("changed single inventory")
    rows = ledger(path)
    validate(rows)
    wide, shape = supplements(o, j)
    if (
        [r["address"] for r in rows[:1152]] != draw_ids(j)
        or rows[1152:] != wide + shape
        or len(rows) != 1200
        or sum(role(r) != 2 for r in rows) != 720
        or sum(r["task"] == TASKS[0] for r in rows) != 824
    ):
        raise ValueError("incorrect fixed schedule")
    return rows[:1152], wide, shape


def inventory(o, w, j):
    offsets, panels, _ = checked(o / f"bank{j}", w, j)
    return offsets, panels, *load(o, j)


def run(o, j):
    folder = o / f"balanced{j}"
    folder.mkdir()
    root = o / f"bank{j}"
    wide, shape = supplements(o, j)
    start = time.monotonic()
    scores = {}
    for i in draw_ids(j):
        _, x, y = native(root, i)
        scores[i] = quality(x, y, i)
    plan = assign(scores, sum(role(r) != 2 for r in wide + shape), ordinary=1152)
    route_s = time.monotonic() - start
    print(j, "routed", route_s, flush=True)
    file = folder / "probe.jsonl"
    observer = TrainingMixture("reference", core="official")
    with file.open("x") as stream:
        for i in sorted(plan):
            tick = time.monotonic()
            info, x, y = native(root, i)
            family, op = plan[i]
            target = y if op == "native" else curved(x, y, i, family)
            table = observer.observe(i, x, target)
            row = observation(info, table, i, family, 0, tick)
            row.update(operation=op, signal=scores[i])
            print(json.dumps(row, allow_nan=False), file=stream)
        for r in wide + shape:
            print(json.dumps(r, allow_nan=False), file=stream)
    save(
        folder / "receipt.json",
        dict(records=digest(file), route_s=route_s, elapsed_s=time.monotonic() - start),
    )
    load(o, j)
    print(j, "done", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("block", type=int, choices=range(48))
    args = p.parse_args()
    run(args.out, args.block)
