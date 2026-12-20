"""What would changing the Stage A refill cadence do to the price?

Only three windows were observed. Recycle their timings in all three cyclic
orders as a stress test. Never count the recycled rows as training examples.
All 1,227 planned Stage A shape records still receive individual work charges.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from extra_cores import calibrated, check, project, verify_anchor
from graph_supply_audit import queue_model, queue_price, schedule_cost, window_budget, worker_cost

ORDER = (3, 6, 12)
MODES = {3: "triple-all", 6: "6-3-3", 12: "12-3-3"}
HOSTS = (52, 54, 56, 62, 64)
SCENARIOS = ("budget", "cpu20")


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".10g") if isinstance(v, float) else v for k, v in row.items()}
            )


def simulate(job, candidate, factor, pace):
    policy = queue_model.Policy("wide", 96, 16, 64, 0, 96, prime=1200, release=True)
    raw = job.estimate(
        policy, factor=factor, workers=candidate.workers, chain=1, prefill=True, gpu_factor=pace
    )
    check(
        raw["scheduled_groups"] == len(job.gpu) and raw["pages"] == 96,
        "missed batch or changed buffer",
    )
    active = job.gpu_total * pace
    elapsed = raw["modeled_s"]
    service = max(raw["reference_service_s"], raw["service_s"])
    cap = min(candidate.ceiling, candidate.workers * job.count / service)
    duration = max(elapsed, job.count / cap)
    return dict(
        active_s=active,
        elapsed_s=elapsed,
        startup_s=raw["startup_seconds"],
        service_s=service,
        ceiling=cap,
        worst_s=raw["max_wait_s"],
        boundary_s=raw["boundary_wait_s"],
        peak_in_flight=raw["peak_in_flight"],
        wait_pct=queue_price.wait(active, duration, 1),
        seconds=duration * candidate.tables / job.count / 0.99,
    )


def replay(base, job, clocks):
    histories = defaultdict(list)
    targets = {
        n: worker_cost.resize(base, n, 1) if n <= base.cores else project(base, n) for n in HOSTS
    }
    for depth in ORDER:
        for i in range(3):
            traces = (job.traces[i:] + job.traces[:i]) * (depth // 3)
            itinerary = queue_model.Work(traces)
            check(itinerary.count == depth * 40000, "wrong length")
            for name in SCENARIOS:
                for n, candidate in targets.items():
                    for mode in ("charged", "warm"):
                        # The normalized costs do not depend on the number of workers.
                        row = clocks[name, 56][mode]
                        price = simulate(itinerary, candidate, row["factor"], row["pace"])
                        if depth == 3 and i == 0 and n <= 56:
                            verify_anchor(clocks[name, n][mode], price, row["factor"], row["pace"])
                        histories[name, n, depth, mode].append(price)
            print(
                f"stage=refill_timing windows={depth} rotation={i} groups={len(itinerary.gpu)}",
                flush=True,
            )
            del itinerary
    return histories


def summarize(rows, depth, mode, scenario, cores):
    check(len(rows) == 3 and depth in ORDER, "wrong number of orders or depth")
    return dict(
        scenario=scenario,
        cores=cores,
        depth=depth,
        rate=mode,
        best_wait_pct=min(r["wait_pct"] for r in rows),
        worst_wait_pct=max(r["wait_pct"] for r in rows),
        max_gap_s=max(r["worst_s"] for r in rows),
        max_boundary_s=max(r["boundary_s"] for r in rows),
        peak_in_flight=max(r["peak_in_flight"] for r in rows),
        ceiling=min(r["ceiling"] for r in rows),
        max_setup_s=max(r["startup_s"] for r in rows),
        max_seconds_per_12k=max(r["seconds"] for r in rows),
    )


def grid(base, trial, windows, histories):
    check(
        len(windows) == 1227 and sum(r["tables"] for r in windows) == 49057200,
        "incorrect Stage A inventory",
    )
    for name in SCENARIOS:
        for n in HOSTS:
            target = worker_cost.resize(base, n, 1) if n <= base.cores else project(base, n)
            for depth in ORDER:
                # The last chain is a partial triple. Charge at least the previous
                # worst wait and duration even if a longer queue hides them.
                support = [d for d in ORDER if d <= depth]

                def worst(mode, key, support=support, name=name, n=n):
                    return max(r[key] for d in support for r in histories[name, n, d, mode])

                charged = schedule_cost.recalibrate(
                    target, worst("charged", "seconds"), worst("charged", "startup_s")
                )
                for extra in (0, 0.1, 0.2):
                    bill = window_budget.estimate(
                        charged, trial, windows, mode=MODES[depth], slowdown=extra
                    )
                    yield dict(
                        scenario=name,
                        cores=n,
                        depth=depth,
                        slowdown_pct=100 * extra,
                        wait_pct=worst("charged", "wait_pct"),
                        warm_wait_pct=worst("warm", "wait_pct"),
                        sessions=bill["sessions"],
                        setup_s=bill["setup_s"],
                        refill_s=bill["refill_s"],
                        work_s=bill["work_s"],
                        a_usd=bill["price"],
                        net_tables_s=bill["net_tables_s"],
                        left_1250=1250 - bill["price"],
                    )


def run(out, **opts):
    base, job, clocks, trial, windows = calibrated(**opts)
    histories = replay(base, job, clocks)
    periods = [summarize(rows, d, m, s, c) for (s, c, d, m), rows in histories.items()]
    prices = list(grid(base, trial, windows, histories))
    out.mkdir(exist_ok=False, parents=True)
    write(out / "refill-wait.csv", periods)
    write(out / "refill-prices.csv", prices)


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
