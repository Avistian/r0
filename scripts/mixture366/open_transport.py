"""Reconstruct selected open-coverage challengers for separate, exploratory replay."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import concentrated
import dense
import exposure
import routed_grid
from breadth_confirm import signal, transform
from confirm import digest
from effective import write_csv
from matched_widths import read
from paired_breadth import decisions
from paired_report import csv_rows
from response import native
from robust_draws import curved
from robust_report import save
from shape_joint import shaped
from wide_joint import WIDTHS
from width_draw import replay

from r0.modules.delivery import read_compact_episode, write_episode
from r0.modules.generation import TrainingMixture


def align(rows, book):
    index = {r["address"]: r for r in decisions(rows, book)}
    return [index[int(r["address"])] for r in book if r["delivered"] == "1"]


def selected(o, w, j, name, book):
    if name == "route":
        rows = routed_grid.load(o, j)[0]
    elif name == "concentrated":
        rows = [r for part in concentrated.load(o, j) for r in part]
    elif name == "exposure":
        rows = [r for part in exposure.inventory(o, w, j)[2:] for r in part]
    elif name in ("strata", "history", "dense"):
        rows = [r for part in dense.inventory(o, w, j)[2:] for r in part]
    else:
        raise ValueError("unknown retained recipe")
    return align(rows, book)


def export(job):
    o, j, stage, settings, r = job
    i, f, op = r["address"], r["family"], r["operation"]
    if 600000 + 120 * j <= i < 600000 + 120 * (j + 1):
        info, t = replay(
            (o / f"wide{j}", i, f, r["setting"]), widths=WIDTHS, classes=r.get("requested_classes")
        )
    else:
        special = 650400 + 120 * j <= i < 650400 + 120 * (j + 1)
        info, x, y = native(o / (f"shape{j}" if special else f"bank{j}"), i)
        if special:
            x = shaped(x, i, op)
            y = curved(x, y, i, f)
        elif op == "curved":
            y = curved(x, y, i, f)
        elif op != "native":
            score = signal(x, y) if i % 3 and f == "graph-augmented" else None
            x, y, label = transform(x, y, i, f, r["setting"], settings[r["task"]][:3], score)
            if label != op:
                raise ValueError("changed response")
        t = TrainingMixture("reference", core="official").observe(i, x, y)
    if info["sha256"] != r["sha256"] or t.identity != r["identity"] or not t.accepted:
        raise ValueError(f"unmatched task at {i}")
    path = stage / f"{t.identity}.npz"
    write_episode(path, t.episode(), available_bytes=8 * 2**20)
    view = read_compact_episode(path)
    if (view.episode_id, view.source_task_id, view.context_count, len(view.query_ids)) != (
        t.identity,
        t.identity,
        614,
        410,
    ):
        raise ValueError("changed episode")
    return dict(identity=t.identity, stratum=f, size=path.stat().st_size, sha256=digest(path))


def hashed(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def run(o, w, root, out, first, workers):
    arms = read(root / "arms.json")
    if digest(root / "ledgers.csv") != arms["ledgers"]:
        raise ValueError("changed inventory index")
    index = {(r["name"], int(r["block"])): r for r in csv_rows(root / "ledgers.csv")}
    out.mkdir()
    receipts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, policy in arms["arms"].items():
            folder = out / name
            stage = folder / "staging"
            stage.mkdir(parents=True)
            tasks = []
            for j in (first, first + 1):
                path = root / name / f"{j}.csv"
                record = index[name, j]
                if digest(path) != record["ledger"]:
                    raise ValueError("changed ledger")
                rows = selected(o, w, j, name, csv_rows(path))
                if (
                    len(rows) != 1008
                    or hashed([r["identity"] for r in rows]) != record["ordered_ids"]
                ):
                    raise ValueError("changed selected order")
                settings = read(o / f"bank{j}/frozen.json")["plans"]["breadth"]
                tasks.extend(
                    pool.map(export, [(o, j, stage, settings, r) for r in rows], chunksize=8)
                )
            if len({t["identity"] for t in tasks}) != 2016:
                raise ValueError("duplicate task")
            data = dict(recipe=hashed(policy), tasks=tasks)
            save(stage / "schedule.json", dict(**data, first=first, identity=hashed(data)))
            size = sum(p.stat().st_size for p in stage.iterdir())
            if size > 2**30:
                raise ValueError("challenger exceeds 1 GiB ready allowance")
            receipts.append(
                dict(
                    name=name,
                    first=first,
                    recipe=data["recipe"],
                    schedule=digest(stage / "schedule.json"),
                    occupied=size,
                    tasks=len(tasks),
                )
            )
            stage.rename(folder / "ready")
            print(name, size, flush=True)
    write_csv(out / "receipts.csv", receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "preserved", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", type=int, choices=(*range(32, 47), *range(48, 63)), default=32)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    run(args.root, args.numeric, args.preserved, args.out, args.first, args.workers)
