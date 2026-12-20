"""Audit producer service and price queue scenarios, with no imputed delivery timings.

Two contiguous traces retain their complete group receipts. Four stopped mid-stream.
Only entire proposal sequences ending in an admission may survive a restart.
"""

import argparse
import json
import math
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import long_hosts
from check_refills import need
from graph_supply import campaign, demand, variable_pool
from graph_supply_audit import (
    contexts,
    later,
    later_wait,
    linked,
    queue_model,
    schedule_cost,
    soak,
    variable,
    window_budget,
    window_wait,
)
from recover_service import salvage
from refill import write


def recover(inputs, folder, key, series, records, actual):
    info = json.loads((folder / "source.json").read_text())
    path = folder / "service.jsonl"
    original = inputs / ("balanced" + key) / "supply.jsonl.gz"
    need(
        info["study"] == key and info["source_sha256"] == contexts.digest(original),
        "wrong interrupted input",
    )
    _, grants, kept, lines, discard = salvage(original, series)
    need(
        info["lines"] == lines
        and info["dropped_partial_attempts"] == discard
        and info["preserved_grants"] == len(grants)
        and info["preserved_attempts"] == len(kept),
        "bad prefix counts",
    )
    with path.open() as f:
        rows = list(map(json.loads, f))
    prefix = grants + kept
    need(rows[: len(prefix)] == prefix, "changed preserved attempts or grants")
    fresh = rows[len(prefix) :]
    need(
        sum(r.get("status") == "accepted" for r in kept) == info["completed_slots"]
        and sum(r.get("status") == "accepted" for r in fresh) == info["restarted"],
        "wrong restart count",
    )
    turns = [[] for _ in series.cases]
    allocations = [[] for _ in series.cases]
    for i, r in enumerate(rows):
        if r["section"] == "grant":
            idx = soak.grant_index(r, len(series.cases))
            allocations[idx].append({k: v for k, v in r.items() if k != "segment"})
        else:
            need(r["section"] == "attempt", "unexpected input record")
            cap = 3 if i < len(prefix) else info["workers"]
            need(0 <= r["worker"] < cap and math.isfinite(r["cpu"]), "unknown worker or duration")
            soak.check_routing(r)
            turns[series.index(r["gid"])].append(r)
    history = []
    before = 0
    for case, end, plan, attempts, pages in zip(
        series.cases, series.ends, records, turns, allocations, strict=True
    ):
        groups = series.groups[before:end]
        events = [dict(r, gid=r["gid"] - before) for r in attempts]
        linked.policies(case, events, [])
        grants_for = campaign.verify(case, pages, events)
        _, counts = variable.inventory(
            replace(case, workers=max(info["workers"], case.workers)),
            groups,
            events,
            overflow=grants_for,
        )
        need(counts["distinct_graphs"] == case.count, "unexpected continuation or source")
        slots = later_wait.proposals(events, case, expected=set(range(case.count)))
        trace = queue_model.Trace(
            str(case.seed), case, groups, slots, [], dict(cold_s=actual["cold_s"])
        )
        gpu = window_wait.useful(trace, actual["mfu_pct"])
        need(
            math.isclose(
                sum(gpu) * actual["mfu_pct"] * 0.01 * demand.PEAK, plan["flops"], rel_tol=1e-12
            ),
            "changed workload",
        )
        history.append(replace(trace, gpu=gpu))
        before = end
    return history, dict(**info, service_sha256=contexts.digest(path))


def summarize(key, history, restarted):
    events = [r for t in history for s in t.turns.values() for r in s.values()]
    admitted = [r for r in events if r["status"] == "accepted"]
    reasons = Counter(r["reason"] for r in events if r["status"] == "refused")
    need(sum(reasons.values()) + len(admitted) == len(events), "unclassified proposal")
    row = dict(
        study=key,
        delivery="service_only" if restarted else "complete_cpu",
        accepted=len(admitted),
        refused=sum(reasons.values()),
        typed_binary=sum(r["group"] == "typed" and r["classes"] == 2 for r in admitted),
        rare=sum(r.get("balance") == "rare" for r in admitted),
        cpu_s=sum(r["cpu"] for r in events),
        worker_wall_s=sum(r["wall"] for r in events),
        refused_wall_s=sum(r["wall"] for r in events if r["status"] == "refused"),
        max_fit=max(r.get("fit_rows", 0) for r in events),
        max_routing=max(r.get("routing_rows", 0) for r in events),
    )
    return row, [dict(study=key, reason=k, count=v) for k, v in sorted(reasons.items())]


def observations(stage, phase, packet, inputs, layout, audit, service):
    logs, receipts, reasons = [], [], []
    measured, ref = later_wait.reference(audit, packet, phase)
    histories = {"measured": ref}
    origins = [dict(workload="measured", sha256=contexts.digest(packet), balance="natural")]
    for mode in ("initial", "heavy", "tail"):
        key = stage + mode.title()
        resumed = key not in {"BInitial", "BTail"}
        if resumed:
            series, records = later.selected(layout, audit, stage, mode, 3, balanced=True)
            history, receipt = recover(inputs, service / key, key, series, records, measured)
            receipts.append(receipt)
        else:
            history = later_wait.local(
                audit,
                layout,
                stage,
                mode,
                3,
                inputs / ("balanced" + key),
                measured,
                balanced=True,
            )
        path = (
            service / key / "service.jsonl"
            if resumed
            else inputs / ("balanced" + key) / "supply.jsonl.gz"
        )
        origins.append(
            dict(
                workload=mode,
                sha256=contexts.digest(path),
                balance=variable_pool.BalancedTall.balance_version,
            )
        )
        row, why = summarize(key, history, resumed)
        print(row, flush=True)
        logs.append(row)
        reasons.extend(why)
        histories[mode] = history
    return measured, histories, origins, logs, receipts, reasons


def compute(stage, phase, packet, inputs, layout, audit, service, out):
    base, trial = window_budget.inputs(audit)
    measured, histories, origins, logs, receipts, reasons = observations(
        stage, phase, packet, inputs, layout, audit, service
    )
    ref = histories["measured"]
    windows = window_budget.inventory(layout)[stage]
    (owner,) = [m for m in base if m.stage == stage]
    case = variable_pool.configuration(phase)
    traces = out / stage
    traces.mkdir()
    depth, clocks, choices = [], list(later_wait.replay("original", ref, measured)), []
    for label, history in histories.items():
        clocks.extend(later_wait.replay(label, history, measured))
    for pages in (16, 48, 64):
        for label, history in histories.items():
            for r in later_wait.replay(label, history, measured, pages=pages):
                depth.append(
                    dict(
                        pages=pages,
                        supported=variable_pool.supports_pages(case, pages),
                        buffer_gib=pages * case.page_bytes / (1 << 30),
                        **r,
                    )
                )
        grid = list(later_wait.grid(histories, measured, pages=pages))
        for target in (30, 50):
            for stress in (1, 1.2):
                choices.append(
                    later_wait.preferred(
                        [
                            r
                            for r in grid
                            if r["target_pct"] == target and r["service_stress"] == stress
                        ]
                    )
                )
    for suffix, data in (
        ("depth", depth),
        ("wait", clocks),
        ("inputs", origins),
        ("buffer", choices),
    ):
        write(traces / f"long-{suffix}.csv", data)
        write(out / f"balanced-{stage.lower()}-long-{suffix}.csv", data)
    for pages in (48, 64):
        rows = list(
            long_hosts.prices(measured, histories, depth, owner, trial[stage], windows, pages)
        )
        write(out / f"{stage.lower()}-balanced-{pages}-scaling.csv", rows)
    return logs, receipts, reasons


def run(inputs, layout, audit, service, long25, long60, early, out):
    out.mkdir()
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as workers:
        jobs = [
            workers.submit(compute, stage, phase, packet, inputs, layout, audit, service, out)
            for stage, phase, packet in (("B", "long25", long25), ("C", "long60", long60))
        ]
        combined = [job.result() for job in jobs]
    logs, receipts, reasons = [
        [row for part in pieces for row in part] for pieces in zip(*combined, strict=True)
    ]
    for pages, tag in ((16, "balanced-"), (48, "balanced-deeper-")):
        folder = out / str(pages)
        schedule_cost.study(
            audit, layout, early, out / "B", out / "C", folder, pages=pages, balanced=True
        )
        for f in folder.glob("*.csv"):
            (out / (tag + f.name)).write_bytes(f.read_bytes())
    need(sum(r["accepted"] for r in logs) == 24800, "wrong workload")
    write(out / "recovered-inputs.csv", receipts)
    write(out / "matched-service.csv", logs)
    write(out / "matched-reasons.csv", reasons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "layout", "audit", "service", "long25", "long60", "early", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
