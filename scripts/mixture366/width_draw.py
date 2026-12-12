"""Reproduce the disjoint CPU width challenge without changing the training API."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
import warnings
from pathlib import Path

import numpy as np
from breadth_confirm import generate
from confirm import digest
from response import N
from robust_control import SOURCE
from robust_draws import curved
from screen import observation, schedule
from upstream import PIN, install, produce

from r0.modules.generation.lib.mixture_table import observe

WIDTHS = (4, 96, 192, 256)
OFFSETS = {36910 + i * 10: 84768 + i * 3600 for i in range(4)}


def wide(job):
    return produce(job, widths=WIDTHS)


def probe(job, *, widths=WIDTHS, classes=None):
    _, i, f, k = job
    start = time.monotonic()
    info, table = replay(job, widths=widths, classes=classes)
    return observation(info, table, i, f, k, start)


def replay(job, *, widths, classes):
    root, i, f, _ = job
    path = root / "native" / str(i)
    info = json.loads(path.with_suffix(".json").read_bytes())
    if (info["index"], info["source"], info["width"], info["seed"], info["regression"]) != (
        i,
        PIN,
        widths[i % len(widths)],
        3660000 + i,
        i % 3 == 0,
    ):
        raise ValueError("unexpected source or width")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    if (
        x.shape != (1024, info["active"])
        or y.shape != (1024,)
        or hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() != info["sha256"]
    ):
        raise ValueError("changed source table")
    target = curved(x, y, i, f, classes=classes)
    # Isolate this diagnostic identity from production, which limits proposals to 64.
    table = observe(
        x=x,
        y=target,
        probabilities=None,
        context=N,
        categories=(),
        seed=366,
        index=i,
        classification=bool(i % 3),
        class_count=10,
        transform="unchanged",
        temperature=None,
        identity="offline-curved-width-366" if classes is None else f"offline-wide-{classes}-366",
    )
    return info, table


def run(args):
    root = args.root
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    install(args.source.resolve())
    root.mkdir()
    panels = root / "panels"
    panels.mkdir()
    for path in (root, panels):
        (path / "frozen.json").write_bytes(args.freeze.read_bytes())
        (path / "native").mkdir()
    draw(root, panels, 88128, OFFSETS)


def draw(root, panels, start, offsets):
    with mp.get_context("fork").Pool(6) as pool:
        pool.map(wide, ((root / "native", i) for i in range(start, start + 240)), chunksize=1)
    jobs = [(root, *j) for j in sorted(schedule(SOURCE / "incumbent.json", start - 6000))[:240]]
    with (root / "probe.jsonl").open("x") as stream, mp.get_context("fork").Pool(5) as pool:
        for record in pool.imap(probe, jobs):
            print(json.dumps(record, allow_nan=False), file=stream)
    with mp.get_context("fork").Pool(7) as pool:
        pool.map(
            produce,
            ((panels / "native", i) for i in range(start + 240, start + 14640)),
            chunksize=1,
        )
    for seed in offsets:
        generate(panels, seed, offsets=offsets)


def check(root, start=88128):
    jobs = [(root, *j) for j in sorted(schedule(SOURCE / "incumbent.json", start - 6000))[:240]]
    with (root / "probe.jsonl").open() as stream, mp.get_context("fork").Pool(3) as pool:
        for line, record in zip(stream, pool.imap(probe, jobs), strict=True):
            original = json.loads(line)
            if original.keys() != record.keys() or any(
                original[k] != record[k]
                for k in record
                if k not in ("audit_rss_kib", "postprocess_s")
            ):
                raise ValueError(f"changed observation {record['address']}")
    print(len(jobs), digest(root / "probe.jsonl"))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.source and args.freeze:
        run(args)
    elif args.source or args.freeze:
        parser.error("supply both source and freeze for generation")
    else:
        check(args.root)
