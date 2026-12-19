"""Resume a rare-class draw in a new directory without changing the proposal sequence."""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import coverage_draw as draw
import coverage_rare
import numpy as np
import torch
import typed_graph
from mixture367 import coverage_policy as policy
from replay_origins import offline, sha


def line(item):
    return (json.dumps(item, allow_nan=False, sort_keys=True) + "\n").encode()


def recover(source, target, raw, jobs):
    """Check all saved decisions, copy admitted tables, retain a short tail for replay."""
    records = list(map(json.loads, raw.splitlines()))
    if b"".join(map(line, records)) != raw:
        raise ValueError("noncanonical or incomplete ledger")
    completed = 0
    retry = b""
    for slot, group in groupby(records, lambda r: r["request"]["slot"]):
        if retry or completed >= len(jobs) or slot != policy.BASE + jobs[completed]:
            raise ValueError("different slot order")
        rows = list(group)
        for j, r in enumerate(rows):
            if (
                j >= 128
                or line(r["request"]) != line(asdict(policy.request(jobs[completed], j)))
                or (r["reason"] == "accepted") != ("sha256" in r)
                or (r["reason"] == "accepted" and j != len(rows) - 1)
            ):
                raise ValueError("different proposal sequence")
        final = rows[-1]
        if final["reason"] == "accepted":
            name = final["identity"] + ".npz"
            if Path(name).name != name or (source / name).is_symlink() or (target / name).exists():
                raise ValueError("unexpected payload path")
            contents = (source / name).read_bytes()
            if sha(contents) != final["sha256"]:
                raise ValueError("different payload hash")
            with (target / name).open("xb") as f:
                f.write(contents)
        elif len(rows) < 128:
            retry = b"".join(map(line, rows))
            continue
        completed += 1
    return completed, retry


def run(args):
    import upstream

    from r0.modules import delivery

    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.ignore_environment:
        raise ValueError("set PYTHONHASHSEED=0")
    sys.addaudithook(offline)
    upstream.install(args.upstream.resolve())
    saved = (args.source / "selection.jsonl").read_bytes()
    top, previous = saved.split(b"\n", 1)
    header = json.loads(top)
    paths = [Path(m.__file__) for m in (draw, typed_graph, policy, coverage_rare)]
    expected = dict(
        version=policy.VERSION,
        plan=coverage_rare.PLAN,
        archive=upstream.ARCHIVE,
        start=header["start"],
        stop=header["stop"],
        attempts=128,
        programs={p.name: sha(p.read_bytes()) for p in paths},
        torch=torch.__version__,
        numpy=np.__version__,
        hash_seed=0,
    )
    if line(expected) != top + b"\n":
        raise ValueError("different generator, plan or numerical environment")
    jobs = coverage_rare.positions(header["start"], header["stop"])
    args.out.mkdir()
    ready = args.out / "ready"
    ready.mkdir()
    completed, retry = recover(args.source / "ready", ready, previous, jobs)
    started = time.monotonic()
    print(f"verified={completed}/{len(jobs)} replay_bytes={len(retry)}", flush=True)
    with (args.out / "selection.jsonl").open("xb") as log:
        log.write(saved[: len(saved) - len(retry)])
        log.flush()
        for n, i in enumerate(jobs[completed:], completed + 1):
            for attempt in range(128):
                req = policy.request(i, attempt)
                if not req.rare or req.task != "binary":
                    raise ValueError("unexpected rare proposal")
                row, episode = draw.sample(req)
                if episode is not None:
                    path = ready / (row["identity"] + ".npz")
                    delivery.write_episode(
                        path, episode, available_bytes=32 << 20, version="compact-episode-fp32-v1"
                    )
                    row.update(sha256=sha(path.read_bytes()))
                result = line(row)
                if retry:
                    if not retry.startswith(result):
                        raise ValueError("interrupted proposal did not replay")
                    retry = retry[len(result) :]
                log.write(result)
                log.flush()
                if episode is not None:
                    break
            if retry:
                raise ValueError("unreplayed proposal")
            print(f"positions={n}/{len(jobs)} seconds={time.monotonic() - started:.1f}", flush=True)
    if not (args.out / "selection.jsonl").read_bytes().startswith(saved):
        raise ValueError("different proposal ledger")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    run(ap.parse_args())
