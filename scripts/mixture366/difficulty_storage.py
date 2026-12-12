"""Measure compact storage and warm replay for panel 36740 from local raw inputs."""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch
from confirm import digest
from difficulty_draw import pair
from response import native
from robust_report import save
from robust_tasks import test_panel

from r0.modules.delivery import read_compact_episode, read_episode, write_episode
from r0.modules.generation import TrainingMixture


def export(job):
    prior, out, r = job
    i = r["address"]
    start = time.monotonic()
    info, x, y = native(prior / "next", i)
    x, y = pair(x, y, i, r["family"], r["setting"], 0)
    t = TrainingMixture("reference", core="official").observe(i, x, y)
    if (info["sha256"], t.identity, t.reason, t.accepted) != (
        r["sha256"],
        r["identity"],
        r["reason"],
        r["accepted"],
    ):
        raise ValueError("unmatched raw task")
    item = dict(
        index=i,
        identity=t.identity,
        family=r["family"],
        task=r["task"],
        width=x.shape[1],
        reason=t.reason,
    )
    if t.accepted:
        episode = t.episode()
        path = out / f"{i}.npz"
        writing = time.monotonic()
        write_episode(path, episode, available_bytes=2**20)
        item.update(
            write_s=time.monotonic() - writing, bytes=path.stat().st_size, sha256=digest(path)
        )
        if read_episode(path) != episode:
            raise ValueError("episode changed in transport")
    item["worker_s"] = time.monotonic() - start
    return item


def measure(prior, out):
    proof = json.loads((prior / "review/tasks-test.json").read_bytes())
    folder = prior / "next/36740"
    if any(digest(folder / f) != sha for f, sha in proof["hashes"].items()):
        raise ValueError("changed panel")
    _, panel = test_panel(prior)
    name = "none/2212110"
    rows = panel[name]
    if len(rows) != 1200 or len({r["address"] for r in rows}) != 1200:
        raise ValueError("bad schedule")
    torch.set_num_threads(1)
    out.mkdir()
    occup = 0
    ready = []
    start = time.monotonic()
    windows = {}
    ledger = out / "trace.jsonl"
    with ledger.open("x") as f, mp.get_context("fork").Pool(8) as pool:
        for record in pool.imap_unordered(export, ((prior, out, r) for r in rows)):
            record["elapsed_s"] = time.monotonic() - start
            if "bytes" in record:
                ready.append(record)
                occup += record["bytes"]
                if len(ready) in (8, 16, 32, 64):
                    windows[len(ready)] = dict(seconds=record["elapsed_s"], bytes=occup)
            print(json.dumps(record), file=f, flush=True)
    wall = time.monotonic() - start
    if len(ready) != proof["results"][name]["counts"]["delivered"]:
        raise ValueError("acceptance mismatch")
    for record in ready:
        if digest(out / f"{record['index']}.npz") != record["sha256"]:
            raise ValueError("file changed")
    times = []
    for _ in range(3):
        start = time.monotonic()
        for r in ready:
            t = read_compact_episode(out / f"{r['index']}.npz")
            if (t.episode_id, t.source_task_id, t.context_count, t.row_count) != (
                r["identity"],
                r["identity"],
                614,
                1024,
            ):
                raise ValueError("changed compact data")
        times.append(time.monotonic() - start)
    save(
        out / "storage.json",
        dict(
            recipe=name,
            panel=36740,
            workers=8,
            trace=digest(ledger),
            attempted=len(rows),
            delivered=len(ready),
            bytes=occup,
            largest=max(r["bytes"] for r in ready),
            elapsed_s=wall,
            ready=windows,
            warm_reads_s=times,
            targets=410 * len(ready),
            consumed="NOT_MEASURED",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    measure(args.prior, args.out)
