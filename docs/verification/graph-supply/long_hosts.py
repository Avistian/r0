"""What if the long stages need more workers to meet the same demand?

Rebuild each local timing trace and reproduce the original 48- and 64-page
estimates before changing any host size or learner clock. No cloud calls.
"""

import argparse
import math
from dataclasses import replace
from pathlib import Path

from check_refills import need, read
from graph_supply import relay, variable_pool
from graph_supply_audit import contexts, later_wait, schedule_cost, window_budget
from refill import write


def trials(layout, audit, reference, records, local, phase, balanced):
    measured, control = later_wait.reference(audit, reference, phase)
    stage = measured["stage"]
    histories = {"measured": control}
    expected = [dict(workload="measured", sha256=contexts.digest(reference), balance="natural")]
    for name, folder in zip(("initial", "heavy", "tail"), local, strict=True):
        histories[name] = later_wait.local(
            audit, layout, stage, name, 3, folder, measured, balanced=balanced
        )
        balance = variable_pool.BalancedTall.balance_version if balanced else "natural"
        expected.append(
            dict(workload=name, sha256=contexts.digest(folder / "supply.jsonl.gz"), balance=balance)
        )
    need(expected == read(records, "long-inputs"), "wrong supply traces")
    return measured, histories


def verify(anchor, trial):
    need(len(anchor) == len(trial) == 8, "wrong replay grid")
    for result in trial:
        (original,) = [
            r
            for r in anchor
            if r["workload"] == result["workload"]
            and float(r["service_stress"]) == result["service_stress"]
        ]
        for k in (
            "tables",
            "workers",
            "groups",
            "target_pct",
            "service_s",
            "startup_s",
            "learner_s",
            "elapsed_s",
            "wait_pct",
            "floor_pct",
            "worker_capacity",
        ):
            need(
                math.isclose(float(original[k]), result[k], rel_tol=1e-8, abs_tol=1e-8),
                "lost anchor " + k,
            )


def prices(measured, histories, reference, base, trial, windows, pages):
    if not variable_pool.supports_pages(variable_pool.configuration(measured["phase"]), pages):
        need(pages in (96, 128), "unknown capacity")
        for history in histories.values():
            series = relay.Series([replace(t.case, pages=pages) for t in history])
            need(series.groups == [g for t in history for g in t.groups], "unmatched packed groups")
            layout = variable_pool.check_resources(series.cases[0], series=series)
            need(
                layout is not None and layout.size <= 64 * series.cases[0].page_bytes,
                "packed footprint",
            )
    need(base.workers == measured["workers"] and base.stage in ("B", "C"), "unmatched allocation")
    for n in range(base.workers, 61, 2):
        owner = replace(base, workers=n, cores=n + 4)
        for pct in (0, 10, 20):
            active = measured["mfu_pct"] / (1 + pct / 100)
            altered = dict(measured, workers=n, mfu_pct=active)
            clocks = [
                r
                for label, history in histories.items()
                for r in later_wait.replay(label, history, altered, pages=pages)
            ]
            if n == base.workers and pct == 0:
                verify([r for r in reference if int(r["pages"]) == pages], clocks)
            for service in (1, 1.2):
                new, loss = schedule_cost.later(owner, clocks, active, service)
                rows = [r for r in clocks if r["service_stress"] == service]
                worst = max(rows, key=lambda r: later_wait.bound(r["wait_pct"], r["floor_pct"]))
                # Apply the time penalty once. Capacity of the live host stays
                # as a floor even at larger allocations. Replay charges any
                # additional queue loss with the longer learner interval.
                b = window_budget.estimate(
                    new, trial, windows, mode="triple-all", slowdown=pct / 100
                )
                yield dict(
                    stage=base.stage,
                    pages=pages,
                    workers=n,
                    cores=n + 4,
                    service=service,
                    learner_extra_pct=pct,
                    worst=worst["workload"],
                    wait_pct=loss,
                    floor_pct=max(r["floor_pct"] for r in rows),
                    fill_s=new.packet_s - new.seconds,
                    work_s=b["work_s"],
                    sessions=b["sessions"],
                    hours=b["paid_hours"],
                    usd=b["price"],
                    wait_pass=loss < 5,
                )


def run(layout, audit, reference, records, local, stage, balanced, out):
    base, trial = window_budget.inputs(audit)
    windows = window_budget.inventory(layout)[stage]
    measured, history = trials(
        layout, audit, reference, records, local, {"B": "long25", "C": "long60"}[stage], balanced
    )
    (control,) = [m for m in base if m.stage == stage]
    logs = read(records, "long-depth")
    out.mkdir()
    for pages in (48, 64):
        rows = list(prices(measured, history, logs, control, trial[stage], windows, pages))
        slots = 61 - control.workers
        need(len(rows) == 6 * ((slots + 1) // 2), "missing CPU setting")
        name = stage.lower() + ("-balanced" if balanced else "-natural")
        write(out / f"{name}-{pages}-scaling.csv", rows)
        print(f"stage={stage} pages={pages} cases={len(rows)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "audit", "reference", "records", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--local", type=Path, nargs=3, required=True)
    p.add_argument("--stage", choices=["B", "C"], required=True)
    p.add_argument("--balanced", action="store_true")
    run(**vars(p.parse_args()))
