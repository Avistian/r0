"""Measure a distinct task split at fixed total source volume and delivery."""

from class_audit import verified
from core_share import role
from effective import validate
from joint_validation import checked, partition
from portfolio import ledger
from report import TASKS
from robust_control import SOURCE
from routed_grid import load
from screen import schedule
from single import options as rank

GRID = [(width, 3, 3, 3, n) for width in (12, 18) for n in (264, 268, 272)]


def addresses(j):
    plan = sorted(schedule(SOURCE / "incumbent.json", max(partition(j)[1].values())))
    ids = []
    for graph, n in [(True, 18), (False, 54)]:
        part = [
            i for i, f, _ in plan if i % 3 and i % 4 in (1, 2) and (f == "graph-augmented") == graph
        ]
        if len(part) < n:
            raise ValueError("short exposure plan")
        ids.extend(part[:n])
    return sorted(ids)


def quota(n):
    return (n, 96, 558 - n), (504 - n, 0, n - 150)


def inventory(o, w, j):
    offsets, panels, raw = checked(o / f"bank{j}", w, j)
    lookup = {r["address"]: r for r in raw["breadth"]}
    base = load(o, j)[0][:1080] + [lookup[i] for i in addresses(j)]
    wide = verified(o, j, ledger(o / f"wide{j}/probe.jsonl"))[:24]
    shape = ledger(o / f"shape{j}/probe.jsonl")[:24]
    rows = base + wide + shape
    validate(rows)
    if (
        len(rows) != 1200
        or sum(role(r) != 2 for r in rows) != 720
        or sum(r["task"] == TASKS[0] for r in rows) != 824
    ):
        raise ValueError("wrong exposure")
    return offsets, panels, base, wide, shape


def options(data, prior, task, grid=GRID, labels=None):
    return rank(data, prior, task, grid, labels, allocation=quota)
