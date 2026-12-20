"""Recheck only interrupted comparisons with one CPU and bounded reference scratch."""

import argparse
import json
from pathlib import Path

from graph_supply import graph, scheduled
from graph_supply.demand import ROWS
from graph_supply.measure import isolate
from graph_supply.worker import describe, work


def cases(records):
    jobs = {(job.rows, job.slot): job for job in scheduled.panel(ROWS)}
    for r in records:
        if r.get("section") not in (None, "scheduled", "parity") or r["status"] == "ok":
            continue
        if r["version"] != graph.VERSION or r.get("width", 512) != 512 or r["rows"] not in ROWS:
            raise ValueError("unexpected address, version or dimensions")
        if "mechanism" in r:
            if (
                r["index"] < 0
                or r["seed"] != 71000000 + r["index"]
                or r["mechanism"] not in (*graph.MECHANISMS, "default")
            ):
                raise ValueError("unexpected mechanism address")
            yield "parity", (r["mechanism"], r["rows"], r["seed"], r["index"])
        else:
            job = jobs.get((r["rows"], r["slot"]))
            if job is None or any(r[k] != v for k, v in vars(job).items()):
                raise ValueError("unexpected scheduled address")
            yield "scheduled", job


def main(args):
    graph.install(args.upstream)

    def rows():
        for path in args.inputs:
            with path.open() as f:
                yield from map(json.loads, f)

    for case, result in isolate(
        work, cases(rows()), workers=1, timeout=args.timeout, memory=args.memory
    ):
        print(json.dumps({**describe(case), **result}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument(
        "--memory", type=int, required=True, help="additional MiB for one comparison"
    )
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("inputs", nargs="+", type=Path)
    main(parser.parse_args())
