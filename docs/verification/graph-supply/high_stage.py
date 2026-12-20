"""Two alternate Stage A height laws for isolated local supply experiments.

Use the same 30,000 mask-test slots, class and source inventory, width law,
conditional observations and support screen. No production recipe changes.
Run plan, then generate, then replay into separate output directories.
"""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from graph_supply import demand, equal, forest, graph, observation, relay, routing, size_law
from graph_supply import variable_pool as pool
from graph_supply_audit import contexts, queue_model, screened, soak, window_wait
from height_cost import check, heights, read, write


def name(lower):
    check(type(lower) is int and lower in (512, 1024), "invalid alternate minimum")
    return f"log-{lower}-4096-m6-screen-1"


class LongA(pool.Extended):
    """Use a distinct height law during group construction only."""

    lower = 1024

    def series(self):
        def height(recipe, cap):
            check(cap == 4096 and recipe == observation.RECIPE, "unrecognized source")
            return heights(np.arange(4097), self.lower)

        with patch.object(size_law, "heights", height):
            return super().series()


class MiddleA(LongA):
    lower = 512


def inventory(workers, lower=1024):
    law = name(lower)
    variant = LongA if lower == 1024 else MiddleA
    check(type(workers) is int and 1 <= workers <= 61, "invalid worker count")
    cases = [variant(**dict(asdict(c), workers=workers)) for c in pool.cases("masked")]
    series = relay.Series(cases)
    summaries = []
    start = 0
    for case, stop in zip(series.cases, series.ends, strict=True):
        groups = series.groups[start:stop]
        check(all(lower <= g.rows <= 4096 and 2 <= g.width <= 512 for g in groups), "invalid table")
        check(sorted(s for g in groups for s in g.slots) == list(range(10000)), "wrong slots")
        totals = [0] * 4
        flops = 0
        for g in groups:
            heads = {bool(case.role(s)[1]) for s in g.slots}
            check(len(heads) == 1, "mixed specialist batch")
            flops += 3 * demand.batch_forward_flops(
                g.rows,
                g.width,
                demand.context_size(g.rows),
                heads.pop(),
                len(g.slots),
                case.schedule(g).balanced().options()["schedule"],
            )
            for pos in g.slots:
                group, k, tag = case.role(pos)
                totals[0] += int(bool(k))
                totals[1] += int(k == 2)
                totals[2] += int(tag == "rare")
                totals[3] += int(group == "equal")
        check(totals == [6667, 3334, 1680, 650], "unexpected mix")
        spec = dict(
            law=law,
            case=asdict(case),
            groups=list(map(asdict, groups)),
            graph=graph.VERSION,
            equal=equal.VERSION,
            observation=observation.VERSION,
            mask=observation.RECIPE,
            screen=screened.VERSION,
            routing=routing.VERSION,
            filter=forest.VERSION,
            signal=forest.SIGNAL_VERSION,
        )
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        summaries.append(
            dict(
                law=law,
                seed=case.seed,
                offset=case.offset,
                workers=workers,
                tables=case.count,
                groups=len(groups),
                classification=totals[0],
                binary=totals[1],
                rare=totals[2],
                equal=totals[3],
                flops=flops,
                min_n=min(g.rows for g in groups),
                max_n=max(g.rows for g in groups),
                min_f=min(g.width for g in groups),
                max_f=max(g.width for g in groups),
                rows=sum(g.rows * len(g.slots) for g in groups),
                features=sum(g.width * len(g.slots) for g in groups),
                digest=key,
            )
        )
        start = stop
    check(series.total == 30000, "wrong length")
    return series, summaries


def validate(folder, expected):
    records = read(folder, "high-plan")
    match = [{k: str(v) for k, v in row.items()} for row in expected]
    check(records == match, "unmatched predeclared plan")


def plan(folder, workers, lower=1024):
    _, summaries = inventory(workers, lower)
    folder.mkdir(exist_ok=False)
    write(folder, "high-plan", summaries)


def generate(folder, workers, declared, upstream, lower=1024):
    law = name(lower)
    series, summaries = inventory(workers, lower)
    validate(declared, summaries)
    graph.install(upstream)
    folder.mkdir(exist_ok=False)
    trace = folder / "supply.jsonl.gz"
    print(f"stage=height_supply law={law} workers={workers} positions={series.total}", flush=True)
    with screened.study():
        soak.supply(series, trace)
    screened.audit(series, trace, folder)
    write(
        folder,
        "high-receipt",
        [
            dict(
                law=law,
                plan=contexts.digest(declared / "high-plan.csv"),
                trace=contexts.digest(trace),
            )
        ],
    )


def delays(traces, base, min_factor, law):
    policy = queue_model.Policy("wide", 96, 16, 64, 0, 96, prime=1200, release=True)
    for target in (30, 50):
        job = queue_model.Work([replace(t, gpu=window_wait.useful(t, target)) for t in traces])
        for extra in (1, 1.2):
            for workers in (45, 49, 53, 57, 61):
                factor = extra * max(1.0, base * min_factor / job.service)
                data = job.estimate(policy, factor=factor, workers=workers, chain=1, prefill=True)
                check(data["live_wait_pct"] is None, "unexpected live clock")
                service = max(data["service_s"], data["reference_service_s"])
                cap = workers * job.count / service
                demand_s = job.gpu_total
                span = max(data["modeled_s"], service / workers)
                check(span > demand_s - 1e-6, "invalid queue span")
                wait = 100 * (1 - 0.99 * demand_s / span)
                yield dict(
                    measured=False,
                    law=law,
                    target_pct=target,
                    cores=workers + 3,
                    stress=extra,
                    tables=job.count,
                    workers=workers,
                    pages=96,
                    demand=job.count / demand_s,
                    reference_s=job.service,
                    applied_factor=factor,
                    service_s=service,
                    ceiling=cap,
                    initial_fill_s=data["startup_seconds"],
                    boundary_s=data["boundary_wait_s"],
                    queue_wait_pct=data["modeled_wait_pct"],
                    max_wait_s=data["max_wait_s"],
                    floor_pct=max(0.0, 100 * (1 - cap * demand_s / job.count)),
                    wait_pct=wait,
                    possible=wait < 5,
                )


def replay(folder, workers, declared, supply, fit, audit, early, lower=1024):
    law = name(lower)
    series, summaries = inventory(workers, lower)
    validate(declared, summaries)
    (receipt,) = read(supply, "high-receipt")
    trace = supply / "supply.jsonl.gz"
    check(
        receipt
        == dict(
            law=law, plan=contexts.digest(declared / "high-plan.csv"), trace=contexts.digest(trace)
        ),
        "changed trace",
    )
    (fit_row,) = read(fit, "fit-receipt")
    (floor,) = read(early, "queue-inputs")
    check(
        floor["control"] == fit_row["control"] and float(floor["floor"]) >= 1, "unmatched control"
    )
    coeff = np.asarray(
        [
            float(fit_row[k])
            for k in ("dispatch", "rows", "cells", "rows_width_squared", "rows_squared")
        ]
    )
    weights = {r["group"]: float(r["ratio"]) for r in read(fit, "host-ratios")}
    (host,) = read(audit, "linked-summary")
    base = float(host["proposal_wall_s"]) * series.total / int(host["tables"])
    traces = list(window_wait.build_traces(series, trace, weights, coeff, host))
    for t, s in zip(traces, summaries, strict=True):
        check(
            math.isclose(sum(window_wait.useful(t, 100)) * demand.PEAK, s["flops"], rel_tol=1e-12),
            "mismatched demand",
        )
    entries = list(delays(traces, base, float(floor["floor"]), law))
    folder.mkdir(exist_ok=False)
    write(folder, "high-service", entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    for job, fields in (
        ("plan", ()),
        ("generate", ("declared", "upstream")),
        ("replay", ("declared", "supply", "fit", "audit", "early")),
    ):
        command = modes.add_parser(job)
        command.add_argument("--lower", type=int, choices=(512, 1024), default=1024)
        command.add_argument("--workers", type=int, required=True)
        for arg in ("folder", *fields):
            command.add_argument("--" + arg, type=Path, required=True)
    args = vars(p.parse_args())
    fn = dict(plan=plan, generate=generate, replay=replay)[args.pop("action")]
    fn(**args)
