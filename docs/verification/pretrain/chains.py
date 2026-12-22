"""Reconcile every local worker request with the planned shapes and live log counter."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from graph_supply import variable_gpu
from pretrain import attempts, engine, plan, prepare, segments
from rehearsal import worker


def check(packet, expected):
    series = worker.series_for(packet)
    first = series.cases[0]
    start = 0
    for case, stop, record in zip(series.cases, series.ends, expected, strict=True):
        tables = classification = work = 0
        for gid in range(start, stop):
            g = series.groups[gid]
            count = len(g.slots)
            cls = bool(case.role(g.slots[0])[1])
            if cls != bool(first.role(g.slots[0])[1]):
                raise ValueError("learner and generator disagree on specialist")
            row = dict(gid=gid, count=count, rows=g.rows, width=g.width, classification=cls)
            work += variable_gpu.batch_flops(row, first, series.groups, engine.Campaign.PROFILE)
            tables += count
            classification += count * cls
        actual = (stop - start, tables, classification, work)
        if actual != tuple(record[k] for k in ("batches", "tables", "classification", "flops")):
            raise ValueError(f"window {record['index']} disagrees with trainer")
        start = stop
    return series.total, len(series.groups)


def requests(records, calls, selection):
    position = 0
    for i, call in enumerate(calls):
        packet = attempts.request(selection, calls, i, "local", "local")
        end = position + call["windows"]
        if packet["first"] != records[position]["first"]:
            raise ValueError("misaligned segment")
        yield packet, records[position:end]
        position = end
    if position != len(records):
        raise ValueError("omitted windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=int, choices=plan.TOTALS, required=True)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    records = prepare.read(args.schedule / "windows.jsonl", args.tables)
    selection = engine.descriptor(args.tables, records)
    calls = list(segments.partition(records))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [
            pool.submit(check, packet, rows) for packet, rows in requests(records, calls, selection)
        ]
        tables = batches = 0
        for i, job in enumerate(jobs, 1):
            count, groups = job.result()
            tables += count
            batches += groups
            print(f"segments={i}/{len(calls)} planned={tables}/{args.tables}", flush=True)
    if tables != args.tables:
        raise ValueError("wrong campaign length")
    print(
        json.dumps(dict(tables=tables, batches=batches, windows=len(records), segments=len(calls)))
    )


if __name__ == "__main__":
    main()
