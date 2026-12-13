"""Time a fresh CPU replay of the locked recipe, with raw source spooling."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import resource
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from concentrated import SLOTS
from confirm import digest
from core_share import role
from crossfit import extra, fit_blocks
from effective import write_csv
from historical import SETTINGS, history
from historical_confirm import delivery
from measure import descriptors
from portfolio import ledger
from reduced_confirm import verify_fit
from response import FAMILIES, native
from robust_draws import curved
from robust_report import save
from routed_draw import assign, quality
from shape_joint import shaped
from stratified import draw_ids
from upstream import install, produce
from wide_joint import WIDTHS, jobs
from width_draw import replay

from r0.modules.generation import TrainingMixture


def verify(actual, expected):
    def canonical(rows):
        return sorted(
            (int(r["address"]), r["identity"], int(r["accepted"]), int(r["delivered"]))
            for r in rows
        )

    if (
        len(actual) != 1200
        or len({int(r["address"]) for r in actual}) != 1200
        or canonical(actual) != canonical(expected)
    ):
        raise ValueError("unmatched proposal ledger")


def features(info, table, family, op):
    if table.accepted:
        table.episode()
    i = info["index"]
    return dict(
        address=i,
        sha256=info["sha256"],
        seconds=info["seconds"],
        task="classification" if i % 3 else "regression",
        family=family,
        operation=op,
        accepted=table.accepted,
        identity=table.identity,
        features=descriptors(table.x, table.context),
    )


def ledger_name(j):
    if j not in range(32, 64):
        raise ValueError("outside reserved split")
    return f"paired{j}" if j >= 48 else f"reduced{j}"


def spool(job):
    raw, i, wide = job
    if wide:
        produce((raw, i), widths=WIDTHS)
    else:
        produce((raw, i))


def signal(job):
    folder, i = job
    _, x, y = native(folder, i)
    return i, quality(x, y, i)


def observe(job):
    folder, i, f, op = job
    info, x, y = native(folder, i)
    target = y if op == "native" else curved(x, y, i, f)
    observer = TrainingMixture("reference", core="official")
    return features(info, observer.observe(i, x, target), f, op)


def draw(folder, j, mapper):
    raw = folder / "native"
    raw.mkdir(parents=True)
    ordinary = draw_ids(j)
    schedule = jobs(j)
    wide = [schedule[i] for i in SLOTS]
    shapes = list(range(650400 + 120 * j, 650400 + 120 * j + 24))
    clock = time.monotonic
    start = clock()
    requests = [(raw, i, True) for i, _, _, _ in wide] + [
        (raw, i, False) for i in ordinary + shapes
    ]
    list(mapper(spool, requests))
    generated = clock()
    observer = TrainingMixture("reference", core="official")
    supplements = []
    for i, f, k, _ in wide:
        active = json.loads((raw / f"{i}.json").read_bytes())["active"]
        classes = 2 if i % 3 and active > 64 else None
        info, table = replay((folder, i, f, k), widths=WIDTHS, classes=classes)
        supplements.append(
            features(
                info, table, f, "native" if f == "graph-augmented" and i % 3 == 0 else "curved"
            )
        )
    shape = []
    for slot, i in enumerate(shapes):
        mode = ("narrow", "masked", "tail", "masked", "tail")[slot // 3 % 5]
        f = FAMILIES[1 + (slot // 3 + slot % 3) % 6]
        info, x, y = native(folder, i)
        x = shaped(x, i, mode)
        table = observer.observe(i, x, curved(x, y, i, f))
        shape.append(features(info, table, f, mode))
    ready = clock()
    scores = dict(mapper(signal, [(folder, i) for i in ordinary]))
    plan = assign(scores, sum(role(r) != 2 for r in supplements + shape), ordinary=1152)
    routed = clock()
    base = list(mapper(observe, [(folder, i, *plan[i]) for i in ordinary]))
    return (base, supplements, shape), dict(
        source_spool=generated - start,
        supplements=ready - generated,
        routing=routed - ready,
        observation=clock() - routed,
    )


def run(args):
    j = args.block
    fit_blocks(j)
    if j < 32 or os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("expected reserved inventory and fixed hash seed")
    lock = args.root / "reduced-lock.json"
    if digest(lock) != args.sha:
        raise ValueError("changed lock")
    policy = json.loads(lock.read_bytes())
    if not policy["advance"] or list(map(list, SETTINGS)) != policy["settings"]:
        raise ValueError("different ranking")
    cpu = time.process_time()
    start = time.monotonic()
    install(args.source.resolve())
    pool = (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"))
        if args.workers > 1
        else nullcontext()
    )
    with pool as workers:
        data, timing = draw(args.dest, j, workers.map if workers else map)
    rows = [r for group in data for r in group]
    seen = {r["sha256"] for r in rows}
    if len(seen) != 1200:
        raise ValueError("source collision")
    tick = time.monotonic()
    ref, files = history(args.numeric, seen)
    if files != policy["reference"]:
        raise ValueError("changed historical inputs")
    for path in files:
        seen.update(r["sha256"] for r in ledger(args.numeric / path))
    add, extended = extra(args.root, j, seen)
    verify_fit(policy, j, extended)
    for t, panels in ref.items():
        panels.extend(add[t])
    timing["fit_load"] = time.monotonic() - tick
    tick = time.monotonic()
    if j >= 48:
        from paired_shapes import revised

        chosen = revised(data, ref, policy["primary"])["primary"]
    else:
        chosen = delivery(data, ref, policy["primary"], small=True, shifted=True, focus=True)[
            "primary"
        ]
    ids = {r["identity"] for r in chosen}
    if len(ids) != 1008:
        raise ValueError("short delivery")
    records = [
        dict(
            address=r["address"],
            identity=r["identity"],
            accepted=int(r["accepted"]),
            delivered=int(r["identity"] in ids),
        )
        for r in rows
    ]
    write_csv(args.dest / "delivery.csv", records)
    timing["rank_and_write"] = time.monotonic() - tick
    elapsed = time.monotonic() - start
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    process = time.process_time() - cpu + children.ru_utime + children.ru_stime
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Open retained candidate outcomes only after writing our own delivery decisions.
    with (args.root / ledger_name(j) / "primary-delivery.csv").open() as stream:
        verify(records, list(csv.DictReader(stream)))
    from concentrated import load

    previous = {r["address"]: r["sha256"] for part in load(args.root, j) for r in part}
    if previous != {r["address"]: r["sha256"] for r in rows}:
        raise ValueError("raw source mismatch")
    result = dict(
        block=j,
        workers=args.workers,
        profile="split" if j >= 48 else "nine",
        largest_child_kib=children.ru_maxrss,
        lock=args.sha,
        delivery=digest(args.dest / "delivery.csv"),
        seconds=timing,
        wall_s=elapsed,
        cpu_s=process,
        peak_kib=peak,
        upstream_median_s=float(np.median([r["seconds"] for r in rows])),
        spool_bytes=sum(p.stat().st_size for p in (args.dest / "native").iterdir()),
        attempts=len(rows),
        accepted=sum(int(r["accepted"]) for r in rows),
        delivered=len(ids),
        delivered_per_s=len(ids) / elapsed,
    )
    save(args.dest / "replay.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sha")
    for name in ("source", "root", "numeric", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("block", type=int, choices=range(32, 64))
    p.add_argument("--workers", type=int, choices=(1, 2, 4, 8, 12, 16), default=1)
    run(p.parse_args())
