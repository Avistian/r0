"""Crash a compact-data consumer with pending work and verify the restored source cursor."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from confirm import digest
from numeric_delivery import BATCH, reader, reopen
from portfolio import ledger
from robust_report import save

SPLIT = 1000
EXIT = 73


def inventory(root, out, split):
    if split:
        from split_delivery import standalone

        return standalone(out, split)
    return reopen(root, out)


def consume(root, out, mode, split=False):
    plan = inventory(root, out, split)
    checkpoint = out / "cursor.json"
    workers, prefetch = (2, 16) if mode == "resume" else (1, 4)
    source = reader(plan, out / "ready", out / mode, workers, prefetch)
    start = time.monotonic()
    try:
        if mode == "resume":
            source.restore(json.loads(checkpoint.read_bytes()))
            if source.cursor != SPLIT:
                raise ValueError("unexpected restart boundary")
        peak = 0
        while source.cursor < len(plan.tasks):
            index = source.cursor
            batch = source.next_batch()
            if [r.episode_id for r in batch] != [
                r.identity for r in plan.tasks[index : index + BATCH]
            ]:
                raise ValueError("changed delivery order")
            peak = max(peak, len(source.waiting) + len(batch))
            if peak > prefetch * BATCH:
                raise ValueError("unbounded prefetch")
            if mode == "interrupt" and index == SPLIT:
                if not source.waiting or source.state_dict()["cursor"] != SPLIT:
                    raise ValueError("interruption requires pending work")
                with checkpoint.open("x") as stream:
                    json.dump(source.state_dict(), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os._exit(EXIT)
            source.acknowledge()
        if source.cursor != len(plan.tasks):
            raise ValueError("incorrect terminal cursor")
        try:
            source.next_batch()
        except StopIteration:
            pass
        else:
            raise ValueError("delivery continued past end")
        save(
            out / mode / "end.json",
            dict(
                cursor=source.cursor,
                peak=peak,
                workers=workers,
                prefetch=prefetch,
                wall=time.monotonic() - start,
            ),
        )
    finally:
        source.close()


def run(root, out, split=False):
    expected = [e.identity for e in inventory(root, out, split).tasks]
    files = {}
    for mode in ("baseline", "interrupt", "resume"):
        if (out / mode).exists():
            raise ValueError("existing trial")
        trial = subprocess.run(
            [
                sys.executable,
                __file__,
                *([str(root)] if root is not None else []),
                str(out),
                "--mode",
                mode,
                *(["--split-sha", split] if split else []),
            ],
            check=False,
        )
        if trial.returncode != (EXIT if mode == "interrupt" else 0):
            raise ValueError(f"{mode} exited {trial.returncode}")
        path = out / mode / "events.jsonl"
        files[mode] = digest(path)
        start = SPLIT if mode == "resume" else 0
        end = SPLIT if mode == "interrupt" else len(expected)
        events = list(ledger(path))
        for kind, bound in (
            ("consumed", end),
            ("delivered", end + BATCH if mode == "interrupt" else end),
        ):
            actual = [(r["exposure"], r["task_id"]) for r in events if r["event"] == kind]
            if actual != list(enumerate(expected[start:bound], start)):
                raise ValueError(f"{mode} {kind} differs")
        if sum(r["targets"] for r in events if r["event"] == "consumed") != 410 * (end - start):
            raise ValueError("wrong target count")
    save(
        out / "restart.json",
        dict(
            events=files,
            checkpoint=digest(out / "cursor.json"),
            source_acknowledged=len(expected),
            pending_replayed=BATCH,
            targets=410 * len(expected),
            interruption=SPLIT,
            baseline=json.loads((out / "baseline/end.json").read_bytes()),
            resume=json.loads((out / "resume/end.json").read_bytes()),
            learner="NOT_RUN",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=("baseline", "interrupt", "resume"))
    p.add_argument("--split-sha", dest="split")
    args = p.parse_args()
    if (args.root is None) != bool(args.split):
        p.error("provide either a candidate 6 root or --split-sha")
    if args.mode:
        consume(args.root, args.out, args.mode, args.split)
    else:
        run(args.root, args.out, args.split)
