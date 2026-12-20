"""Price deeper queues after verifying the storage plan and actual input chains."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import capacity
import long_hosts
import recovered_prices
from check_refills import need, read
from graph_supply import relay
from graph_supply_audit import later_wait, window_budget
from queue_storage import verify
from refill import write


def footprint(folder, stage, pages):
    (summary,) = [
        r for r in read(folder, "staging-peaks") if r["stage"] == stage and int(r["pages"]) == pages
    ]
    rows = read(folder, f"{stage.lower()}-staging-{pages}")
    chains, tables = (115, 822400) if stage == "B" else (34, 120400)
    need(
        len(rows) == len(set(r["seed"] for r in rows)) == chains == int(summary["chains"]),
        "incomplete staging plan",
    )
    need(
        sum(int(r["tables"]) for r in rows) == tables == int(summary["tables"]),
        "wrong planned workload",
    )
    limit = 64 * (104 if stage == "B" else 240) * 2**20
    need(
        all(
            r["stage"] == stage
            and int(r["pages"]) == pages
            and 0 < int(r["bytes"]) <= int(r["limit_bytes"]) == limit
            for r in rows
        ),
        "unbounded plan",
    )
    peak = max(int(r["bytes"]) for r in rows)
    need(
        peak == int(summary["maximum"])
        and int(summary["limit"]) == limit
        and int(summary["measured_plan"]) <= limit,
        "inconsistent staging summary",
    )
    return peak


def compute(stage, phase, packet, inputs, layout, audit, service, folder, out):
    base, trial = window_budget.inputs(audit)
    measured, histories, origins, *_ = recovered_prices.observations(
        stage, phase, packet, inputs, layout, audit, service
    )
    need(
        origins == read(folder, f"balanced-{stage.lower()}-long-inputs"), "changed service records"
    )
    (owner,) = [m for m in base if m.stage == stage]
    windows = window_budget.inventory(layout)[stage]
    depths, choices = [], []
    for pages in (96, 128):
        peak = footprint(folder, stage, pages)
        for label, history in histories.items():
            series = relay.Series([replace(t.case, pages=pages) for t in history])
            allocation = verify(series)
            control = label == "measured"
            name = "staging-control" if control else f"{stage.lower()}-staging-{pages}"
            expected = [
                r
                for r in read(folder, name)
                if r["stage"] == stage
                and int(r["pages"]) == pages
                and int(r["seed"]) == series.cases[0].seed
            ]
            need(
                len(expected) == 1 and {k: str(v) for k, v in allocation.items()} == expected[0],
                "unexpected shapes or storage",
            )
            for r in later_wait.replay(label, history, measured, pages=pages):
                depths.append(dict(pages=pages, buffer_bytes=allocation["bytes"], **r))
        grid = list(later_wait.grid(histories, measured, pages=pages))
        for target in (30, 50):
            for stress in (1, 1.2):
                result = later_wait.preferred(
                    [r for r in grid if r["target_pct"] == target and r["service_stress"] == stress]
                )
                need(not result["supported"], "old rule now permits this buffer")
                choices.append(
                    dict(
                        stage=stage,
                        pages=pages,
                        peak_plan_bytes=peak,
                        target_pct=target,
                        service_stress=stress,
                        cores=result["cores"],
                        worst=result["worst_trace"],
                        bound_pct=result["bound_pct"],
                        wait_pass=result["wait_pass"],
                    )
                )
        rows = list(
            long_hosts.prices(measured, histories, depths, owner, trial[stage], windows, pages)
        )
        write(out / f"{stage.lower()}-packed-{pages}-scaling.csv", rows)
        print(
            stage,
            pages,
            "eligible at measured pace",
            sum(
                int(r["wait_pass"])
                for r in rows
                if r["learner_extra_pct"] == 0 and r["service"] == 1
            ),
            flush=True,
        )
    write(out / f"packed-{stage.lower()}-long-depth.csv", depths)
    write(out / f"packed-{stage.lower()}-targets.csv", choices)


def run(inputs, layout, audit, service, long25, long60, folder, out):
    out.mkdir()
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as workers:
        jobs = [
            workers.submit(
                compute, stage, phase, packet, inputs, layout, audit, service, folder, out
            )
            for stage, phase, packet in (("B", "long25", long25), ("C", "long60", long60))
        ]
        for job in jobs:
            job.result()


def combine(guarded, screened, folder, out):
    windows, first = capacity.inputs(guarded, screened, folder)
    later = []
    for stage in "BC":
        for depth in (96, 128):
            footprint(folder, stage, depth)
        fixed = capacity.verify_long(folder, windows, stage, "balanced")
        deeper = capacity.verify_long(folder, windows, stage, "packed")
        need(fixed.keys().isdisjoint(deeper), "duplicate allocation")
        later.append(fixed | deeper)
    rows = list(capacity.compare(first, later))
    need(len(rows) == 36, "missing combinations")
    out.mkdir()
    capacity.write(out, "packed-combined-hosts", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="operation", required=True)
    for cmd, fields in (
        ("price", "inputs layout audit service long25 long60 folder out"),
        ("verify", "guarded screened folder out"),
    ):
        sub = cmds.add_parser(cmd)
        for key in fields.split():
            sub.add_argument(key, type=Path)
    args = vars(parser.parse_args())
    fn = run if args.pop("operation") == "price" else combine
    fn(**args)
