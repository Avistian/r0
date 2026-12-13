"""Reproduce the paired ledgers or generate a new block through the public profile."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from r0.modules.generation import TrainingMixture


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder, request):
    path = folder / "native" / str(request.address)
    data = json.loads(path.with_suffix(".json").read_bytes())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as raw:
        x, y = raw["x"], raw["y"]
    if (
        data["index"] != request.address
        or data["seed"] != request.seed
        or data["source"] != request.source
        or data["width"] != request.width
        or data["regression"] == request.classification
        or x.shape != (1024, data["active"])
        or hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() != data["sha256"]
    ):
        raise ValueError("unmatched upstream source")
    return x, y


def replay(plan, folder, library, block, workers, out):
    requests = plan.inventory_requests(block)
    bank = {r.address: read(folder, r) for r in requests}
    started = time.monotonic()
    inventory = plan.ranked_inventory(block, bank, library=library, workers=workers)
    elapsed = time.monotonic() - started
    delivered = {r.address for r in inventory.delivered}
    if Counter(r.family for r in inventory.draws) != plan.weights:
        raise ValueError("unmatched proposal counts")
    if (
        len(set(inventory.source_hashes)) != 1200
        or sum(r.table.classification for r in inventory.delivered) != 654
    ):
        raise ValueError("unmatched split counts")
    rows = []
    for r in inventory.draws:
        if r.address in delivered and (
            not r.table.accepted or r.table.x.flags.writeable or r.table.y.flags.writeable
        ):
            raise ValueError("invalid admitted episode")
        if r.address in delivered and (
            r.table.x.shape[1] > 64 or r.operation in ("narrow", "tail", "masked")
        ):
            r.table.episode()
        rows.append(
            dict(
                address=r.address,
                identity=r.table.identity,
                accepted=int(r.table.accepted),
                delivered=int(r.address in delivered),
            )
        )
    if len(rows) != 1200 or len(delivered) != 1008:
        raise ValueError("wrong inventory volume")
    path = out / f"{block}.csv"
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(
        block=block,
        recipe=plan.identity,
        delivery=sha(path),
        accepted=sum(r["accepted"] for r in rows),
        delivered=len(delivered),
        wide=sum(r.table.x.shape[1] > 64 for r in inventory.delivered),
        narrow=sum(r.table.x.shape[1] < 5 for r in inventory.delivered),
        workers=workers,
        seconds=elapsed,
    )


def _generate(job):
    from upstream import produce

    folder, request = job
    return produce((folder, request.address), widths=(request.width,) * 4)


def fresh(args, plan):
    from upstream import ARCHIVE, PIN, install

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("use PYTHONHASHSEED=0 for pinned upstream")
    install(args.fresh_source.resolve())
    requests = plan.inventory_requests(args.fresh_block)
    if any((r.source, r.archive_sha256) != (PIN, ARCHIVE) for r in requests):
        raise ValueError("unrecognized upstream recipe")
    folder = args.raw / str(args.fresh_block) / "native"
    folder.mkdir(parents=True)
    started = time.monotonic()
    with mp.get_context("fork").Pool(args.workers) as pool:
        ids = pool.map(_generate, [(folder, r) for r in requests])
    if ids != [r.address for r in requests]:
        raise ValueError("changed request order")
    elapsed = time.monotonic() - started
    sources = [json.loads((folder / f"{i}.json").read_bytes()) for i in ids]
    record = dict(
        block=args.fresh_block,
        source=PIN,
        archive=ARCHIVE,
        workers=args.workers,
        attempts=len(ids),
        errors=sum("error" in row for row in sources),
        seconds=elapsed,
        median_seconds=float(np.median([row["seconds"] for row in sources])),
        requested_widths=Counter(row["width"] for row in sources),
        library=sha(args.library),
        raw_hash=hashlib.sha256(
            json.dumps([row.get("sha256") for row in sources]).encode()
        ).hexdigest(),
    )
    with (args.out / "fresh.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    if record["errors"]:
        raise ValueError("fresh source refusal")


def run(args):
    root = (
        Path(__file__).resolve().parents[2]
        / "docs/verification/issue366/search/strata/paired-results"
    )
    plan = TrainingMixture(feasible_wide=args.feasible_wide)
    if TrainingMixture().identity != sha(root / "recipe.json"):
        raise ValueError("changed recipe")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.fresh_source:
        if args.fresh_block < 64:
            raise ValueError("fresh blocks start at 64")
        plan.inventory_requests(args.fresh_block)
    if sha(args.library) != plan.ranking_library_sha256:
        raise ValueError("unrecognized split ranking library")
    args.out.mkdir()
    if args.fresh_source:
        fresh(args, plan)
    with (root / "scaling/replay-split-all.csv").open() as stream:
        expected = {int(r["block"]): r["delivery_sha256"] for r in csv.DictReader(stream)}
    with (args.out / "summary.csv").open("x") as stream:
        writer = None
        blocks = [args.fresh_block] if args.fresh_source else range(args.first, args.last + 1)
        for block in blocks:
            result = replay(
                plan, args.raw / str(block), args.library, block, args.workers, args.out
            )
            if not args.fresh_source and result["delivery"] != expected[block]:
                raise ValueError(f"unmatched source decisions on block {block}")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(result), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            print(block, result["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "library", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", type=int, choices=range(48, 64), default=48)
    p.add_argument("--last", type=int, choices=range(48, 64), default=63)
    p.add_argument(
        "--fresh-source",
        type=Path,
        help="Generate one new block from an existing pinned archive.",
    )
    p.add_argument("--fresh-block", type=int, help="Fresh inventory number, 64 or later.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--feasible-wide", action="store_true")
    args = p.parse_args()
    if args.fresh_block is not None and not args.fresh_source:
        p.error("--fresh-block requires --fresh-source")
    if args.fresh_block is None:
        args.fresh_block = 64
    if args.fresh_source and (args.first, args.last) != (48, 63):
        p.error("choose either a retained range or the fresh block")
    if args.first > args.last:
        p.error("first block must precede or equal last")
    run(args)
