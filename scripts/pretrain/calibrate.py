"""One CPU-only, synthetic-only calibration or independent paired check for 45M.

The operator binds the source checkpoint and evidence digest to one segment.
Only plain bounded scores and trees enter the job packet. Neither challenges
nor model snapshots are included in the worker source archive.
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import torch
from graph_supply import adaptive, dev_worker, graph, on_track

from . import challenges, curriculum_fit

_STATE = {}


def verify(tasks, rows):
    for (trial, i, task), row in zip(tasks, rows, strict=True):
        if row["index"] != i or tuple(row["role"]) != task:
            raise ValueError("different challenge inventory")
        if row.get("outcome") == "exhausted":
            if row["attempts"] != 128 or "address" in row:
                raise ValueError("unaccounted challenge refusal")
        elif row["address"] != challenges.address(trial, i, row["attempts"] - 1):
            raise ValueError("different challenge proposal")


def _execute(args):
    return challenges.challenge(*args, _STATE["heads"], _STATE["models"])


def _fit_rows(tasks, file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    verify(tasks, rows)
    return curriculum_fit.fit([r for r in rows if r.get("outcome") != "exhausted"])


def meta(stage, first, through, checkpoint, snapshot, trial, count):
    return dict(
        version=adaptive.VERSION,
        stage=stage,
        first=first,
        through=through,
        checkpoint=checkpoint,
        snapshot=snapshot,
        trial=trial,
        count=count,
    )


def read_fit(directory, info):
    fitted = json.loads((directory / "fit.json").read_bytes())
    common = ("version", "stage", "first", "through", "checkpoint", "snapshot")
    if any(fitted[k] != info[k] for k in common) or fitted["trial"] == info["trial"]:
        raise ValueError("invalid matched experiment")
    path = directory / "rows.jsonl"
    if on_track.file_digest(path) != fitted["rows_sha256"]:
        raise ValueError("changed synthetic calibration")
    tasks = challenges.tasks(info["stage"], info["first"], fitted["trial"], fitted["count"])
    models = _fit_rows(tasks, path)
    if models != fitted["models"]:
        raise ValueError("changed risk estimates")
    return models


def run(args):
    if torch.cuda.is_available() or not 1 <= args.cores <= 16:
        raise ValueError("expected local CPU-only challenge workers")
    torch.set_num_threads(1)
    graph.install(args.upstream)
    record = json.loads((args.snapshot / "record.json").read_bytes())
    if record["approved"] is not True:
        raise ValueError("unapproved source checkpoint")
    info = meta(
        args.stage,
        args.first,
        record["through"],
        record["checkpoint"],
        record["sha256"],
        args.trial,
        args.count,
    )
    if not 0 <= args.first - record["through"] <= 1_080_000:
        raise ValueError("stale calibration snapshot")
    tasks = challenges.tasks(args.stage, args.first, args.trial, args.count)
    heads = dev_worker.restore(args.snapshot / "observation.pt", info["snapshot"])
    models = read_fit(args.compare, info) if args.compare else None
    _STATE.update(heads=heads, models=models)
    start = time.monotonic()
    args.out.mkdir()
    path = args.out / "rows.jsonl"
    try:
        # The isolated Linux parent initializes only pinned CPU weights.
        # Each worker receives fresh graph addresses, never any user data.
        with (
            multiprocessing.get_context("fork").Pool(args.cores) as pool,
            path.open("x") as f,
        ):
            for i, row in enumerate(pool.imap(_execute, tasks), 1):
                print(json.dumps(row, allow_nan=False), file=f)
                if i == 1 or i % 100 == 0 or i == len(tasks):
                    f.flush()
                    print(
                        f"stage=challenge completed={i}/{len(tasks)} "
                        f"seconds={time.monotonic() - start:.2f}",
                        flush=True,
                    )
    finally:
        _STATE.clear()
    info["rows_sha256"] = on_track.file_digest(path)
    if models is None:
        models = _fit_rows(tasks, path)
        on_track._commit(args.out / "fit.json", dict(**info, models=models))
    else:
        results = [json.loads(line) for line in path.read_text().splitlines()]
        verify(tasks, results)
        report = curriculum_fit.compare(results)
        info["fit_sha256"] = on_track.file_digest(args.compare / "fit.json")
        on_track._commit(args.out / "paired.json", dict(**info, report=report))
        print(json.dumps(report, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--stage", choices="ABC", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
