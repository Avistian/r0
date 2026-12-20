"""What if Stage A could use the whole host? Planning sensitivity only.

The standard pricing grid never grants credit for more producer cores than
the linked A100 trial actually used. This separate exercise assumes unchanged
per-producer cost through 61 producers. It charges for all additional cores
and retains the A100 learner and setup floors. No cloud calls.
"""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

from graph_supply_audit import (
    contexts,
    queue_model,
    queue_price,
    schedule_cost,
    selection_cost,
    soak,
    window_budget,
    window_wait,
)


def check(test, message):
    if not test:
        raise ValueError(message)


def project(base, cores):
    check(
        type(cores) is int
        and cores in (56, 58, 60, 62, 64)
        and (base.stage, base.cores, base.workers, base.memory_gib) == ("A", 56, 53, 48),
        "wrong host or measurement",
    )
    workers = cores - 3
    return replace(
        base,
        phase="linear-projection",
        cores=cores,
        workers=workers,
        ceiling=base.ceiling * workers / base.workers,
    )


def close(x, y):
    return math.isclose(float(x), float(y), abs_tol=1e-8, rel_tol=1e-8)


def verify_anchor(given, row, factor, pace):
    # First reproduce the published 56-core queue using the unrounded inputs.
    expected = dict(row, factor=factor, pace=pace)
    for k in ("active_s", "elapsed_s", "startup_s", "service_s", "ceiling", "factor", "pace"):
        check(close(given[k], expected[k]), f"unmatched original clock: {k}")


def source(receipt, control, trace, service, pace):
    check(
        receipt["measured"] == "False"
        and receipt["plan"] == window_budget.PLAN
        and receipt["control"] == control
        and receipt["trace"] == trace
        and 1 <= float(receipt["floor"]) < math.inf
        and close(receipt["service"], service)
        and close(receipt["pace"], pace),
        "wrong supply trace or calibration",
    )


def grid(base, job, clocks, trial, windows):
    for name in ("budget", "cpu10", "cpu20"):
        anchor = clocks[name, 56]
        for cores in (56, 58, 60, 62, 64):
            candidate = project(base, cores)
            factor = float(anchor["charged"]["factor"])
            rates = {}
            for mode in ("charged", "warm"):
                speed = float(anchor[mode]["pace"])
                row, _ = queue_price.run_queue(
                    job, candidate, workers=cores - 3, factor=factor, pace=speed
                )
                if cores == 56:
                    verify_anchor(anchor[mode], row, factor, speed)
                rates[mode] = schedule_cost.early(candidate, dict(row, cores=cores))
            first, loss = rates["charged"]
            for extra in (0, 0.1, 0.2):
                bill = window_budget.estimate(
                    first, trial, windows, mode="triple-all", slowdown=extra
                )
                yield dict(
                    measured=False,
                    scenario=name,
                    cores=cores,
                    slowdown_pct=100 * extra,
                    ceiling=first.ceiling,
                    wait_pct=loss,
                    warm_wait_pct=rates["warm"][1],
                    a_usd=bill["price"],
                    net_tables_s=bill["net_tables_s"],
                    left_1250=1250 - bill["price"],
                    left_900=900 - bill["price"],
                )


def read(root, name):
    with (root / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def calibrated(
    audit, layout, paths, control, controls, folder, rates, repeat, inline, signal, redraw
):
    stages, trials = window_budget.inputs(audit)
    base = stages[0]
    windows = window_budget.inventory(layout)["A"]
    series = soak.validate(windows[:3], 5, 96, recipe="C128M6")
    trace = folder / "supply.jsonl.gz"
    (receipt,) = read(rates, "queue-inputs")
    _, coef, weights, _, gpu = window_wait.calibrate(audit, paths, control, controls)
    job = queue_model.Work(list(window_wait.build_traces(series, trace, weights, coef, gpu)))
    pace = queue_price.pacing(base, job.count, job.gpu_total, float(gpu["wait_pct"]))
    source(receipt, contexts.digest(control), contexts.digest(trace), job.service, pace)
    _, addition = selection_cost.costs(controls, signal, redraw)
    floor, _ = queue_price.compare_costs(controls, control, repeat, inline, addition)
    check(close(receipt["floor"], floor), "different host cost")
    clocks = schedule_cost.groups(read(rates, "queue-rates"))
    for name, extra in (("budget", 1), ("cpu10", 1.1), ("cpu20", 1.2)):
        factor = queue_price.load_factor(base, job.service, job.count, floor, extra)
        # Reconstruct unrounded multipliers before replay, since rounding
        # on either clock can change a near-tie between workers.
        for mode, speed in (("charged", pace), ("warm", 1.0)):
            r = clocks[name, 56][mode]
            check(close(r["factor"], factor) and close(r["pace"], speed), "different stress")
            r.update(factor=factor, pace=speed)
    return base, job, clocks, trials["A"], windows


def run(out, **opts):
    rows = list(grid(*calibrated(**opts)))
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "audit",
        "layout",
        "control",
        "controls",
        "folder",
        "rates",
        "out",
        "repeat",
        "inline",
        "signal",
        "redraw",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--paths", type=Path, nargs=3, required=True)
    run(**vars(p.parse_args()))
