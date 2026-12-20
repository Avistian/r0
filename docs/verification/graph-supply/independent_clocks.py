"""What if the learner and producers change speed independently?

One CPU owner per proposal, three support cores, one GPU. Change the learner
clock inside the simulation. Keep the warm pace as a separate exposure test
and preserve the measured per-table floor in every price. No job submission.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import refill
from extra_cores import calibrated, check, project, verify_anchor
from graph_supply_audit import queue_model, schedule_cost, window_budget, worker_cost


def options():
    # Keep the original hosts, a smaller host and the capacity transition
    # at each learner rate. Include 64 even if all smaller hosts fail.
    for name in ("budget", "cpu20"):
        for pct in (0, 10, 20):
            hosts = {
                ("budget", 0): (52, 54, 56, 60, 62, 64),
                ("budget", 10): (48, 50, 52, 54, 56, 58, 60, 64),
                ("budget", 20): (44, 46, 48, 50, 52, 54, 56, 64),
                ("cpu20", 0): (54, 56, 60, 62, 64),
                ("cpu20", 10): (54, 56, 58, 60, 62, 64),
                ("cpu20", 20): (52, 54, 56, 60, 62, 64),
            }
            for n in hosts[name, pct]:
                yield name, pct, n


def host(base, n):
    return worker_cost.resize(base, n, 1) if n <= 56 else project(base, n)


def runs(base, job, clocks):
    histories = defaultdict(list)
    candidates = {n: host(base, n) for _, _, n in options()}
    for depth in refill.ORDER:
        for i in range(3):
            traces = (job.traces[i:] + job.traces[:i]) * (depth // 3)
            itinerary = queue_model.Work(traces)
            check(itinerary.count == depth * 40000, "missing input")
            for name, pct, n in options():
                for mode in ("charged", "warm"):
                    row = clocks[name, 56][mode]
                    speed = row["pace"] * (1 + pct / 100)
                    test = refill.simulate(itinerary, candidates[n], row["factor"], speed)
                    if pct == 0 and depth == 3 and i == 0 and n in (52, 54, 56):
                        verify_anchor(clocks[name, n][mode], test, row["factor"], speed)
                    histories[name, pct, n, mode].append(test)
            print(
                f"stage=independent windows={depth} rotation={i} groups={len(itinerary.gpu)}",
                flush=True,
            )
            del itinerary
    return histories


def summary(base, trial, windows, histories):
    check(len(windows) == 1227 and sum(w["tables"] for w in windows) == 49057200, "incorrect plan")
    for name, pct, n in options():
        c = host(base, n)
        charged = histories[name, pct, n, "charged"]
        warm = histories[name, pct, n, "warm"]
        check(len(charged) == len(warm) == 9, "incomplete depth or rotation")
        minimum = base.seconds * (1 + pct / 100)
        duration = max(minimum, max(r["seconds"] for r in charged))
        fill = max(r["startup_s"] for r in charged)
        case = schedule_cost.recalibrate(c, duration, fill)
        # Duration already includes the learner penalty. Applying slowdown
        # again would also inflate the generator bottleneck a second time.
        bill = window_budget.estimate(case, trial, windows, mode="12-3-3", slowdown=0)
        yield dict(
            scenario=name,
            learner_extra_pct=pct,
            cores=n,
            linear=n > 56,
            wait_pct=max(r["wait_pct"] for r in charged),
            warm_wait_pct=max(r["wait_pct"] for r in warm),
            ceiling=min(r["ceiling"] for r in charged),
            measured_floor_s=minimum,
            charged_s=max(r["seconds"] for r in charged),
            warm_s=max(r["seconds"] for r in warm),
            fill_s=case.packet_s - case.seconds,
            sessions=bill["sessions"],
            setup_s=bill["setup_s"],
            refill_s=bill["refill_s"],
            work_s=bill["work_s"],
            a_usd=bill["price"],
            net_tables_s=bill["net_tables_s"],
        )


def run(out, **opts):
    base, job, clocks, trial, windows = calibrated(**opts)
    result = list(summary(base, trial, windows, runs(base, job, clocks)))
    out.mkdir(exist_ok=False)
    refill.write(out / "independent-clocks.csv", result)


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
