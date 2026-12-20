"""Independently replay pre-admission variable graph draws at the campaign boundaries."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from graph_supply import campaign, graph, measure, scheduled, variable, variable_pool


def panel():
    """Choose slots deterministically before observing any outcome, including refusals."""
    templates = [
        ("holdC", 0, 2000),
        ("long25", 48_000_000, 400),
        ("long60", 49_999_600, 400),
    ]
    for phase, first, count in templates:
        case = replace(
            variable_pool.configuration(phase),
            seed=38001,
            offset=campaign.start(first),
            count=count,
        )
        slots = {s: g for g in case.series() for s in g.slots}
        for slot in range(count):
            if case.role(slot)[0] == "equal":
                continue
            g = slots[slot]
            job = variable.issue(slot, g.rows, count, case.offset, 0, None, role=case.role)
            yield case.stage, job, g.width


def compare(case):
    _, job, width = case
    return scheduled.paired(job, width=width)


def run(upstream, workers, timeout, memory):
    graph.install(upstream)
    for (stage, job, width), result in measure.isolate(
        compare, panel(), workers=workers, timeout=timeout, memory=memory
    ):
        yield dict(stage=stage, width=width, version=graph.VERSION, **asdict(job), **result)


def summary(source, out):
    import hashlib

    from . import profile, report

    data = source.read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    lookup = {r["address"]: r for r in rows}
    jobs = list(panel())
    if not len(rows) == len(lookup) == len(jobs):
        raise ValueError("incomplete or duplicated address")
    for stage, job, width in jobs:
        r = lookup[job.address]
        expected = dict(stage=stage, width=width, version=graph.VERSION, **asdict(job))
        if not all(r[k] == v for k, v in expected.items()):
            raise ValueError("variable parity case changed")
    result = []
    for stage in ("A", "B", "C"):
        for role in ("native", "typed", "history", "nine-wide"):
            selected = [r for r in rows if r["stage"] == stage and r["group"] == role]
            result.append(
                dict(stage=stage, role=role, **profile.parity(selected, variable_width=True))
            )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "campaign-parity", result)
    report._write(
        out,
        "campaign-input",
        [
            dict(
                version=graph.VERSION,
                sha256=hashlib.sha256(data).hexdigest(),
                **profile.parity(rows, variable_width=True),
            )
        ],
    )
    return all(not (r["incomplete"] or r["failed"]) and r["comparable"] for r in result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_mutually_exclusive_group(required=True)
    command.add_argument("--upstream", type=Path)
    command.add_argument("--audit", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--memory", type=int, default=2800)
    args = p.parse_args()
    if args.audit:
        if not args.out:
            p.error("supply --out for offline verification")
        raise SystemExit(0 if summary(args.audit, args.out) else 1)
    for row in run(args.upstream, args.workers, args.timeout, args.memory):
        print(json.dumps(row, allow_nan=False), flush=True)
