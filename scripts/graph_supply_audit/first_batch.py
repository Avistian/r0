"""Model first-batch latency and readiness using previously audited A100 traces.

Change the initial ordering of already active pages. Preserve the observed
task inventory, timing samples, retry order and number of groups. This is
a queueing model. It cannot certify hardware performance or approve spend.
"""

import argparse
from pathlib import Path

from . import queue_model as model
from . import report


def cases(traces):
    label = traces[0].name
    if label == "linked-0":
        if len(traces) != 2 or traces[0].case.count != 10_000:
            raise ValueError("unexpected linked trial")
        # A local capacity control has no device warmup to overlap.
        yield label + "-limited", traces[:1], 2, 96, False
        for pages in (64, 96):
            for workers in (41, 45, 53):
                yield "linked", traces, workers, pages, True
    elif label in ("contextA", "contextA2"):
        for pages in (64, 96):
            yield label, traces, 61, pages, True
    else:
        raise ValueError("use the two 40k or the linked Stage A trial")


def results(paths):
    for path in paths:
        traces = model.read(path)
        # Each case uses the same demands. Only the order and startup allowance differ.
        prior = study = None
        for label, chosen, workers, pages, startup in cases(traces):
            if prior != label:
                study = model.Work(chosen)
                prior = label
            for prime in (0, 1, 400, 1200, 2400):
                r = study.estimate(
                    model.Policy("fill", pages, 16, 64, 0, 96, prime=prime),
                    workers=workers,
                    startup=startup,
                    prefill=True,
                )
                # The first warmup and the first table can overlap. Keep both
                # clocks visible and charge all elapsed time after startup.
                yield dict(
                    trace=label,
                    tables=study.count,
                    workers=workers,
                    pages=pages,
                    initial_tables=prime,
                    first_ready_s=r["first_ready_s"],
                    fill_tables=r["fill_tables"],
                    fill_s=r["fill_s"],
                    start_s=r["startup_seconds"],
                    wait_pct=r["modeled_wait_pct"],
                    live_s=r["modeled_s"],
                    combined_s=r["startup_seconds"] + r["modeled_s"],
                    service_s=r["service_s"],
                    peak_in_flight=r["peak_in_flight"],
                )


def run(paths, out):
    out.mkdir(exist_ok=False, parents=True)
    records = []
    for row in results(paths):
        print(
            f"trace={row['trace']} workers={row['workers']} pages={row['pages']} "
            f"prime={row['initial_tables']} first={row['first_ready_s']:.3f} "
            f"fill={row['fill_s']:.3f} wait={row['wait_pct']:.2f}% total={row['combined_s']:.1f}",
            flush=True,
        )
        records.append(row)
    report._write(out, "first-batch", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    run(args.paths, args.out)
