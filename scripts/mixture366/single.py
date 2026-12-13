"""One fixed 1200-source schedule with synthetic history and skew coverage."""

import numpy as np
from allocation import matrix
from core_share import role
from effective import validate
from historical import SETTINGS, distances, greedy
from joint_validation import partition
from report import TASKS
from robust_control import SOURCE
from routed_grid import load, quotas
from screen import schedule
from wide_score import wide_order

SHAPES = ((12, 3, 3, 3), (18, 3, 3, 3), (12, 3, 6, 6), (18, 3, 6, 6))
GRID = [(*shape, n) for shape in SHAPES for n in (280, 296, 312)]


def addresses(j):
    offset = min(partition(j)[1].values())
    plan = sorted(schedule(SOURCE / "incumbent.json", offset))[1080:]
    ids = []
    for clf, graph, count in [
        (True, True, 12),
        (True, False, 36),
        (False, True, 6),
        (False, False, 18),
    ]:
        part = [i for i, f, _ in plan if bool(i % 3) == clf and (f == "graph-augmented") == graph]
        if len(part) < count:
            raise ValueError("insufficient scheduled sources")
        ids.extend(part[:count])
    return sorted(ids)


def tail_weights(panels):
    data = np.vstack(panels)[:, 5:7]
    if not np.isfinite(data).all():
        raise ValueError("invalid reference")
    high = np.quantile(data, 0.9, axis=0)
    return 1.0 + 2.0 * (data > high).any(axis=1)


def proposals(o, j, regular, wide, shape):
    routed = load(o, j)[0][:1080]
    lookup = {r["address"]: r for r in regular}
    rows = routed + [lookup[i] for i in addresses(j)]
    pool = rows + wide[:24] + shape[:24]
    validate(pool)
    if (
        len(pool) != 1200
        or sum(role(r) != 2 for r in pool) != 720
        or sum(r["task"] == TASKS[0] for r in pool) != 800
    ):
        raise ValueError("unmatched single inventory")
    return rows, wide[:24], shape[:24]


def options(
    data,
    prior,
    task,
    grid=GRID,
    labels=None,
    *,
    allocation=quotas,
    wide_priority=wide_order,
    reservations=None,
):
    base, wide, shape = data
    rows = sorted(
        [r for r in base if r["accepted"] and r["task"] == task], key=lambda r: r["address"]
    )
    roles = np.array([role(r) for r in rows])
    radius = distances(matrix(rows, False), prior[task])
    t = TASKS.index(task)
    groups = [
        wide_priority(wide, task),
        *[
            [r for r in shape if r["accepted"] and r["task"] == task and r["operation"] == op]
            for op in ("narrow", "masked", "tail")
        ],
    ]
    fixed = {}
    for key in grid:
        counts = reservations(key, t) if reservations else tuple(n * (2 - t) // 3 for n in key[:4])
        extra = [r for group, n in zip(groups, counts, strict=True) for r in group[:n]]
        if len(extra) == sum(counts):
            need = np.array(allocation(key[4])[t]) - np.bincount(
                [role(r) for r in extra], minlength=3
            )
            if np.all(need >= 0) and np.all(need <= np.bincount(roles, minlength=3)):
                fixed[key] = (extra, need)
    choices = {}
    for label in range(len(SETTINGS) * (1 + t)) if labels is None else labels:
        width, decay = SETTINGS[label % len(SETTINGS)]
        weights = tail_weights(prior[task]) if label >= len(SETTINGS) else None
        kernel = np.clip((1.2 - radius / width) * 2.5, 0, 1)
        for key, (extra, need) in fixed.items():
            rest = [rows[i] for i in greedy(kernel, roles, need, decay, weights=weights)]
            choices[(*key, label)] = sorted(extra + rest, key=lambda r: r["address"])
    return choices


def inventory(o, w, j):
    from class_audit import verified
    from joint_validation import checked
    from portfolio import ledger

    offsets, panels, raw = checked(o / f"bank{j}", w, j)
    wide = verified(o, j, ledger(o / f"wide{j}/probe.jsonl"))
    shape = ledger(o / f"shape{j}/probe.jsonl")
    return offsets, panels, *proposals(o, j, raw["breadth"], wide, shape)
