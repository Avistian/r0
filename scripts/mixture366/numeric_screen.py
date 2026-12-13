"""Measure density adjustments on 18 reused panels without selecting on external benchmarks."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from allocation import FLOORS, matrix, measure, order
from balance import GROUPS, source
from balance_audit import OFFSETS, PAIRS, packet
from breadth_audit import TASKS, inputs, load_test
from core_audit import fill
from core_external import frontier
from core_share import role
from effective import write_csv
from frontier_external import measure as opened
from report import KEYS
from robust_report import save

EVERY = (*GROUPS, *PAIRS)
NAMES = ("margin", "behavior", "native")


def keys():
    broad = list(
        product(
            (4, 12, 32),
            (0.8, 1, 1.15, 1.3, 1.5, 1.8, 2.1, 2.5),
            (0.8, 1, 1.15, 1.3, 1.6),
            (0.8, 1, 1.2),
            NAMES,
        )
    )
    values = (1.05, 1.1, 1.15, 1.2, 1.25)
    local = list(product((8, 12, 16), values, values, (0.9, 0.95, 1, 1.05, 1.1), NAMES))
    return broad, local


def indices(pool, settings, plans):
    x = matrix(pool, False)
    labels = np.array([role(z) for z in pool])
    positions = {}
    ids = []
    for k, cat, mid, wide, name in settings:
        if k not in positions:
            rank = order(x, "relative", neighbors=k)
            pos = np.empty(len(x))
            pos[rank] = np.arange(len(x)) + 1
            positions[k] = pos
        width = x[:, KEYS.index("width")]
        numeric = x[:, KEYS.index("categorical")] == 0
        priority = (
            positions[k]
            / np.where(numeric, cat, 1)
            / np.where((width > 16) & (width <= 32), mid, 1)
            / np.where(width > 32, wide, 1)
        )
        idx = np.argsort(priority, kind="stable")
        groups = [idx[labels[idx] == i] for i in range(3)]
        _, _, n, c = plans[name]["classification"]
        ids.append(np.sort(np.r_[groups[0][:n], groups[1][:c], groups[2][: 672 - n - c]]))
    return np.stack(ids)


def panel(a, b, task, pool, ids, local):
    target = [r for r in a if r["accepted"] and r["task"] == task]
    native = [r for r in b if r["task"] == task]
    size = min(len(target), sum(r["accepted"] for r in native), ids.shape[1])
    values = measure(matrix(target, False), matrix(pool, False), ids, size, FLOORS)
    probes = measure(matrix(target, True), matrix(pool, True), ids, size, [0.01] * 4)
    tables, metadata, arena = local
    index = np.zeros((len(ids) + 1, len(native)), dtype=np.int32)
    index[0] = np.arange(1, len(native) + 1)
    index[1:, : ids.shape[1]] = ids + len(native) + 1
    pad = dict(task="padding", accepted=False, classes=0)
    names, hits = opened(
        task, a, [pad, *native, *pool], index, metadata, arena, list(tables[task].values())
    )
    return names, np.column_stack(
        [values[:, 0], np.quantile(values, 0.1, axis=1), np.median(probes, axis=1), hits[1:]]
    )


def run(args):
    local = inputs(args)
    frozen = packet(args.balance)
    plans = frozen["core"]
    broad, refine = keys()
    settings = list(dict.fromkeys(broad + refine))
    args.out.mkdir()
    all_scores = []
    for pair in EVERY:
        if pair in PAIRS:
            panels, raw = load_test(
                args.balance / "validation", pair, frozen["plans"], offsets=OFFSETS
            )
            rows = raw["breadth"]
        else:
            panels, rows = source(args, pair)
        pools = [
            sorted(
                [r for r in rows if r["task"] == t and r["accepted"]], key=lambda r: r["address"]
            )
            for t in TASKS
        ]
        ids = indices(pools[0], settings, plans)
        lookup = {r["address"]: i for i, r in enumerate(pools[1])}
        reg = np.stack(
            [
                sorted(
                    lookup[r["address"]]
                    for r in fill(rows, "regression", plans[name]["regression"], [])
                )
                for name in NAMES
            ]
        )
        by_name = [NAMES.index(key[-1]) for key in settings]
        for seed, (a, b) in zip(pair, panels, strict=True):
            cn, c = panel(a, b, TASKS[0], pools[0], ids, local)
            rn, r = panel(a, b, TASKS[1], pools[1], reg, local)
            r = r[by_name]
            scores = np.column_stack([c[:, :3], r[:, :3], c[:, 3:], r[:, 3:]])
            labels = cn + rn
            with (args.out / f"{seed}.csv").open("x") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(
                    [
                        "k",
                        "numeric",
                        "middle",
                        "wide",
                        "policy",
                        "clf",
                        "clf10",
                        "clf_probe",
                        "reg",
                        "reg10",
                        "reg_probe",
                        *labels,
                    ]
                )
                for key, row in zip(settings, scores, strict=True):
                    writer.writerow([*key, *row])
            all_scores.append(scores)
            print(seed, flush=True)
    data = np.stack(all_scores)
    low = data.min(axis=0)
    margin = np.minimum(low[:, :2].min(axis=1) - 0.85, low[:, 3:5].min(axis=1) - 0.8)
    records = [
        dict(
            policy=n,
            k=k,
            numeric=a,
            middle=b,
            wide=c,
            coarse=int(key in broad),
            refined=int(key in refine),
            min_clf=min(v[:2]),
            min_reg=min(v[3:5]),
            behavior=min(v[2], v[5]),
            margin=m,
            passed=int(m >= 0),
        )
        for key, v, m in zip(settings, low, margin, strict=True)
        for k, a, b, c, n in [key]
    ]
    for prefix, v, scale in [
        ("mean", data[:, :, 6:].sum(axis=0), 1800),
        ("floor", low[:, 6:], 100),
    ]:
        for record, scores in zip(records, v, strict=True):
            record.update(
                {prefix + "_" + n: round(x / scale, 6) for n, x in zip(labels, scores, strict=True)}
            )
        for tag, mask in [("all", np.ones(len(records), bool)), ("passing", margin >= 0)]:
            for record, flag in zip(records, frontier(v, mask), strict=True):
                record[prefix + "_" + tag] = flag
    write_csv(args.out / "leaderboard.csv", records)
    ranked = sorted(
        [r for r in records if r["passed"]],
        key=lambda r: (r["margin"], r["behavior"]),
        reverse=True,
    )
    weights = [[r[k] for k in ("numeric", "middle", "wide")] for r in ranked]
    if any((r["policy"], r["k"]) != ("margin", 12) for r in ranked):
        raise ValueError("unexpected policy")
    save(args.out / "weights.json", weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "prior",
        "difficulty",
        "frontier",
        "breadth",
        "width",
        "balance",
        "out",
        "cache",
        "openml",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())
