"""Publish paired inventories from frozen CPU replays to the prepared-only reader."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from concentrated import load
from confirm import digest
from numeric_delivery import Entry, Schedule, checked
from paired_breadth import decisions
from paired_report import csv_rows
from response import native
from robust_draws import curved
from robust_report import save
from shape_joint import shaped
from wide_joint import WIDTHS
from width_draw import replay

from r0.modules.delivery import read_episode, write_episode
from r0.modules.generation import TrainingMixture

RESULTS = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/paired-results"
)
RECIPE = "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
LEDGERS = "e6f068fb11f94d92ed56b387f9ec3119bf07f677e82ad37a8fc5ea3a61371fbb"
CAP = 600 * 2**20


def pinned(j, path):
    audit = RESULTS / "scaling/replay-split-all.csv"
    if digest(audit) != LEDGERS:
        raise ValueError("unmatched ledger index")
    hashes = {int(r["block"]): r["delivery_sha256"] for r in csv_rows(audit)}
    if digest(RESULTS / "recipe.json") != RECIPE or digest(path) != hashes.get(j):
        raise ValueError("unmatched recipe or ledger")
    return csv_rows(path)


def selected(root, j):
    base, wide, shape = load(root, j)
    records = decisions(base + wide + shape, pinned(j, root / f"paired{j}/primary-delivery.csv"))
    rows = [r for r in records if r["delivered"]]
    if len(rows) != 1008 or len({r["identity"] for r in rows}) != 1008:
        raise ValueError("invalid delivery count")
    return rows


def export(job):
    raw, stage, r = job
    i, f, op = r["address"], r["family"], r["operation"]
    if r["width"] in WIDTHS:
        info, t = replay(
            (raw, i, f, r["setting"]),
            widths=WIDTHS,
            classes=2 if i % 3 and r["active"] > 64 else None,
        )
    else:
        info, x, y = native(raw, i)
        if op in ("narrow", "tail", "masked"):
            x = shaped(x, i, op)
        if op != "native":
            y = curved(x, y, i, f)
        t = TrainingMixture("reference", core="official").observe(i, x, y)
    if info["sha256"] != r["sha256"] or t.identity != r["identity"] or not t.accepted:
        raise ValueError("changed selected task")
    episode = t.episode()
    path = stage / f"{t.identity}.npz"
    write_episode(path, episode, available_bytes=4 * 2**20)
    if read_episode(path) != episode:
        raise ValueError("changed transport")
    item = Entry(t.identity, f, digest(path), path.stat().st_size)
    checked(stage, item)
    return item


def publish(root, raw, out, first, workers):
    start = time.monotonic()
    stage = out / "staging"
    out.mkdir()
    stage.mkdir()
    tasks = []
    occupied = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j in (first, first + 1):
            folder = raw / str(j)
            pinned(j, folder / "delivery.csv")
            rows = selected(root, j)
            for item in pool.map(export, [(folder, stage, r) for r in rows], chunksize=4):
                tasks.append(item)
                occupied += item.size
                if occupied > CAP:
                    raise ValueError("payload exceeds publication cap")
    plan = Schedule(tuple(tasks), recipe=RECIPE)
    save(
        stage / "schedule.json",
        dict(identity=plan.identity, recipe=RECIPE, first=first, tasks=[asdict(t) for t in tasks]),
    )
    occupied = sum(p.stat().st_size for p in stage.iterdir())
    if occupied > CAP:
        raise ValueError("inventory exceeds publication cap")
    stage.rename(out / "ready")
    save(
        out / "published.json",
        dict(
            identity=plan.identity,
            recipe=RECIPE,
            first=first,
            occupied=occupied,
            workers=workers,
            tasks=len(tasks),
            cap=CAP,
            schedule=digest(out / "ready/schedule.json"),
            seconds=time.monotonic() - start,
        ),
    )


def standalone(out, expected_sha):
    folder = out / "ready"
    path = folder / "schedule.json"
    if digest(path) != expected_sha:
        raise ValueError("untrusted schedule digest")
    receipt = json.loads((out / "published.json").read_bytes())
    manifest = json.loads(path.read_bytes())
    first = manifest["first"]
    plan = Schedule(tuple(Entry(**r) for r in manifest["tasks"]), recipe=RECIPE)
    if not (
        first in range(48, 63)
        and plan.identity == manifest["identity"] == receipt["identity"]
        and receipt["recipe"] == manifest["recipe"] == RECIPE
        and first == receipt["first"]
        and len(plan.tasks) == receipt["tasks"] == 2016
        and expected_sha == receipt["schedule"]
        and {p.name for p in folder.iterdir()}
        == {"schedule.json", *(f"{t.identity}.npz" for t in plan.tasks)}
        and sum(p.stat().st_size for p in folder.iterdir())
        == receipt["occupied"]
        <= receipt["cap"]
        == CAP
    ):
        raise ValueError("changed split inventory")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "raw", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", type=int, choices=range(48, 63), default=48)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    publish(args.root, args.raw, args.out, args.first, args.workers)
