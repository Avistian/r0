"""Measure eight CPU workers from pinned upstream generation through inventory admission."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from confirm import digest
from diversity366 import selections
from diversity_audit import fresh
from measure import descriptors
from response import native, response
from robust_draws import curved
from robust_report import save
from upstream import install, produce

from r0.modules.delivery import read_compact_episode, read_episode, write_episode
from r0.modules.generation import TrainingMixture


def export(job):
    out, r, variant = job
    i, f, k = r["address"], r["family"], r["setting"]
    start = time.monotonic()
    produce((out / "native", i))
    info, x, y = native(out, i)
    raw_s = time.monotonic() - start
    if variant:
        from breadth_confirm import signal, transform

        quality = signal(x, y) if i % 3 and f == "graph-augmented" else None
        x, y, operation = transform(x, y, i, f, k, variant[r["task"]], quality)
        if (operation, quality) != (r["operation"], r["signal"]):
            raise ValueError("changed response law")
    elif f in ("factor", "graph-augmented"):
        y = curved(x, y, i, f)
    else:
        _, y = response(x, y, i, f, k)
    t = TrainingMixture("reference", core="official").observe(i, x, y)
    stats = descriptors(t.x, t.context)
    if (info["sha256"], t.identity, t.reason, t.accepted, stats) != (
        r["sha256"],
        r["identity"],
        r["reason"],
        r["accepted"],
        r["features"],
    ):
        raise ValueError("changed task")
    item = dict(
        address=i,
        task=r["task"],
        family=f,
        identity=t.identity,
        accepted=t.accepted,
        reason=t.reason,
        features=stats,
        raw_s=raw_s,
    )
    if variant:
        item["operation"] = operation
    if t.accepted:
        path = out / "spool" / f"{i}.npz"
        episode = t.episode()
        write_episode(path, episode, available_bytes=2**20)
        if read_episode(path) != episode:
            raise ValueError("changed transport")
        item.update(payload=path.stat().st_size, sha256=digest(path))
    item["worker_s"] = time.monotonic() - start
    return item


def measure(upstream, root, out):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    install(upstream.resolve())
    data = [r for _, _, rows in fresh(root, 1) for r in rows]
    prepare(out, data, root / "fresh/36810-delivery.csv")


def prepare(out, data, delivery, *, variant=None, selector=None):
    (out / "native").mkdir(parents=True)
    (out / "spool").mkdir()
    trace = out / "trace.jsonl"
    raw = []
    start = time.monotonic()
    with trace.open("x") as stream, mp.get_context("fork").Pool(8) as pool:
        for record in pool.imap_unordered(export, ((out, r, variant) for r in data)):
            record["elapsed_s"] = time.monotonic() - start
            raw.append(record)
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            if len(raw) % 200 == 0:
                print(len(raw), flush=True)
    generated = time.monotonic() - start
    raw.sort(key=lambda r: r["address"])
    selected = selector(raw) if selector else dict(selections(raw, "relative"))[1008]
    wall = time.monotonic() - start
    with delivery.open() as stream:
        ids = [r["identity"] for r in csv.DictReader(stream) if int(r["delivered"])]
    if ids != [r["identity"] for r in selected] or len(set(ids)) != 1008:
        raise ValueError("different inventory")
    times = []
    for _ in range(3):
        start = time.monotonic()
        for r in selected:
            item = read_compact_episode(out / "spool" / f"{r['address']}.npz")
            if (item.episode_id, item.source_task_id, item.context_count, item.row_count) != (
                r["identity"],
                r["identity"],
                614,
                1024,
            ):
                raise ValueError("invalid compact episode")
        times.append(time.monotonic() - start)
    sizes = [r["payload"] for r in selected]
    windows = {
        k: dict(
            first=sum(sizes[:k]), max=max(sum(sizes[i : i + k]) for i in range(len(sizes) - k + 1))
        )
        for k in (8, 16, 32, 64)
    }
    save(
        out / "storage.json",
        dict(
            workers=8,
            trace=digest(trace),
            delivery=digest(delivery),
            raw_files_bytes=sum(p.stat().st_size for p in (out / "native").iterdir()),
            spool_bytes=sum(r.get("payload", 0) for r in raw),
            selected_bytes=sum(sizes),
            windows=windows,
            attempts=len(raw),
            accepted=sum(r["accepted"] for r in raw),
            delivered=len(ids),
            targets=410 * len(ids),
            generation_s=generated,
            ready_s=wall,
            warm_reads_s=times,
            episodes_per_s=len(ids) / wall,
            targets_per_s=410 * len(ids) / wall,
            consumed="NOT_MEASURED",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "root", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    measure(args.upstream, args.root, args.out)
