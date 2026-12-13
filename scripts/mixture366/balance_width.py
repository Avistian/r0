"""Explore narrower reservation budgets on the three fixed allocation rules."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from allocation import FLOORS, matrix, measure, order
from allocation_audit import PAIRS as PRIOR
from balance_audit import OFFSETS, PAIRS, START, packet
from breadth_audit import TASKS, inputs, load_test
from core_audit import fill, role
from core_external import frontier
from effective import write_csv
from frontier_external import measure as opened
from width_audit import budget
from width_draw import OFFSETS as OLD

NAMES = ("margin", "behavior", "native")
GRID = list(product(NAMES, range(0, 25, 3), range(0, 31, 3)))


def indices(base, extra, task, plans):
    regular = [r for r in base if r["accepted"] and r["task"] == task]
    other = [r for r in extra if r["accepted"] and r["task"] == task]
    pool = sorted(regular + other, key=lambda r: r["address"])
    index = {r["address"]: i for i, r in enumerate(pool)}
    _, small, big = budget(extra, True)
    groups = []
    for narrow in (True, False):
        part = [r for r in other if (r["width"] == 4) == narrow]
        ranking = order(matrix(part, False), "relative", neighbors=min(12, len(part) - 1))
        groups.append([part[i] for i in ranking])
    ranks = {}
    rows = []
    factor = 2 if task == TASKS[0] else 1
    for name, s, b in GRID:
        key = plans[name][task]
        k, mode, n, c = key
        if mode:
            raise ValueError("expected global ranking")
        if k not in ranks:
            ranks[k] = [regular[i] for i in order(matrix(regular, False), "relative", neighbors=k)]
        fixed = groups[0][: min(s, small) * factor // 3] + groups[1][: min(b, big) * factor // 3]
        chosen = list(fixed)
        for j, count in enumerate((n, c, 336 * factor - n - c)):
            need = count - sum(role(r) == j for r in fixed)
            if need < 0:
                raise ValueError("reservation exceeds quota")
            chosen.extend([r for r in ranks[k] if role(r) == j][:need])
        ids = sorted(index[r["address"]] for r in chosen)
        if len(set(ids)) != 336 * factor:
            raise ValueError("insufficient inventory")
        if (s, b) in ((0, 0), (12, 15), (24, 30)):
            expected = sorted(index[r["address"]] for r in fill(base, task, key, fixed))
            if ids != expected:
                raise ValueError("independent selection mismatch")
        rows.append(ids)
    return pool, np.array(rows)


def screen(task, panels, base, extra, plans, local):
    tables, metadata, arena = local
    pool, idx = indices(base, extra, task, plans)
    for a, b in panels:
        target = [r for r in a if r["accepted"] and r["task"] == task]
        native = [r for r in b if r["task"] == task]
        n = min(len(target), sum(r["accepted"] for r in native), idx.shape[1])
        values = measure(matrix(target, False), matrix(pool, False), idx, n, FLOORS)
        behavior = measure(matrix(target, True), matrix(pool, True), idx, n, [0.01] * 4)
        padded = np.zeros((len(idx) + 1, len(native)), dtype=np.int32)
        padded[0] = np.arange(1, len(native) + 1)
        padded[1:, : idx.shape[1]] = idx + len(native) + 1
        pad = dict(task="padding", accepted=False, classes=0)
        names, hits = opened(
            task, a, [pad, *native, *pool], padded, metadata, arena, list(tables[task].values())
        )
        yield (
            names,
            np.column_stack(
                [
                    values[:, 0],
                    np.quantile(values, 0.1, axis=1),
                    np.median(behavior, axis=1),
                    hits[1:],
                ]
            ),
        )


def run(args):
    local = inputs(args)
    plans = packet(args.out)["core"]
    folder = args.out / "budgets"
    folder.mkdir()
    panels_by_seed = []
    for j, pair in enumerate((*PRIOR, *PAIRS)):
        prior = j < 2
        root = args.width / "panels" if prior else args.out / "validation"
        offsets = OLD if prior else OFFSETS
        config = json.loads((root / "frozen.json").read_bytes())["plans"]
        panels, raw = load_test(root, pair, config, offsets=offsets)
        seed = (36906 if prior else 37006) + j % 2
        removed = set(np.random.default_rng(seed).permutation(200)[:10])
        base = [r for i, r in enumerate(raw["breadth"]) if i // 12 not in removed]
        path = (args.width if prior else root / "aux") / "probe.jsonl"
        wide = [json.loads(line) for line in path.read_text().splitlines()]
        start = 88128 if prior else START
        if [r["address"] for r in wide] != list(range(start, start + 240)):
            raise ValueError("unexpected auxiliary bank")
        extra = wide[j % 2 * 120 : (j % 2 + 1) * 120]
        for r in extra:
            r["operation"] = (
                "native"
                if r["family"] == "graph-augmented" and r["task"] == "regression"
                else "curved"
            )
        for seed, (cn, c), (rn, r) in zip(
            pair, *(screen(t, panels, base, extra, plans, local) for t in TASKS), strict=True
        ):
            labels = cn + rn
            scores = np.column_stack([c[:, :3], r[:, :3], c[:, 3:], r[:, 3:]])
            with (folder / f"{seed}.csv").open("x") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(
                    [
                        "policy",
                        "narrow",
                        "wide",
                        "clf",
                        "clf10",
                        "clf_probe",
                        "reg",
                        "reg10",
                        "reg_probe",
                        *labels,
                    ]
                )
                for key, row in zip(GRID, scores, strict=True):
                    writer.writerow([*key, *row])
            panels_by_seed.append(scores)
            print(seed, flush=True)
    data = np.stack(panels_by_seed)
    minima = data.min(axis=0)
    margins = np.minimum(minima[:, :2].min(axis=1) - 0.85, minima[:, 3:5].min(axis=1) - 0.8)
    rows = [
        dict(
            policy=n,
            narrow=s,
            wide=b,
            min_clf=min(v[:2]),
            min_reg=min(v[3:5]),
            margin=m,
            min_behavior=min(v[2], v[5]),
            passed=int(m >= 0),
        )
        for (n, s, b), v, m in zip(GRID, minima, margins, strict=True)
    ]
    for prefix, v, scale in [
        ("mean", data[:, :, 6:].sum(axis=0), 800),
        ("floor", minima[:, 6:], 100),
    ]:
        for record, scores in zip(rows, v, strict=True):
            record.update(
                {prefix + "_" + n: x / scale for n, x in zip(labels, scores, strict=True)}
            )
        for tag, mask in [("all", np.ones(len(rows), bool)), ("passing", margins >= 0)]:
            for record, flag in zip(rows, frontier(v, mask), strict=True):
                record[prefix + "_" + tag] = flag
    write_csv(folder / "leaderboard.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("width", "out", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    run(p.parse_args())
