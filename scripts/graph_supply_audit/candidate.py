"""Audit an ordered shape trial matrix and the two-table checkpoint comparison."""

import math
from dataclasses import asdict

from graph_supply import candidate, demand, variable

from . import delivery, law_sweep, sweep
from .clocks import check, close


def checkpoint(r, proposals):
    check(
        (r["rows"], r["width"], r["batch"]) == (4096, 512, 2)
        and [t["address"] for t in proposals] == [1010116515, 1000100005]
        and all(t["rows"] == 4096 and t["width"] == 512 for t in proposals),
        "paired checkpoint inputs",
    )
    if r["status"] == "refused":
        check(
            any(t["status"] == "refused" and t.get("reason") for t in proposals), "missing refusal"
        )
        return [r]
    check(all(t["status"] == "accepted" for t in proposals), "checkpoint inputs")
    if r["status"] == "oom":
        check(bool(r["reason"]), "missing memory refusal")
        return [r]
    check(r["status"] == "complete" and len(r["updates"]) == 6, "paired checkpoint status")
    flops = 3 * 12 * demand.forward_flops(4096, 512, 3072, True, pooled=True)
    check(
        all(
            t["classification"] is True
            and t["count"] == 2
            and 0 <= t["loss"] < math.inf
            and 0 <= t["grad_norm"] < math.inf
            for t in r["updates"]
        )
        and r["tables"] == 12
        and r["flops"] == flops
        and r["seconds"] > 0
        and close(r["mfu"], flops / (312e12 * r["seconds"]))
        and close(r["tables_per_second"], 12 / r["seconds"])
        and all(
            0 <= r[k] < math.inf
            for k in ("loss_ref", "loss_test", "relative_gradients", "relative_predictions")
        )
        and 0 < r["peak_gib"] <= 82,
        "paired checkpoint metrics",
    )
    return [{k: v for k, v in r.items() if k != "updates"}]


def results(events):
    sweep.verify_dispatch(events)
    comparison = checkpoint(delivery._one(events, "paired-checkpoint"), events["proposal"])
    cases = candidate.trials()
    controls = events["case"]
    totals = events["law"]
    steps = events["shape-update"]
    check(
        not events["shape-failure"] and not events["trial-skip"] and len(totals) == len(cases),
        "all candidates required",
    )
    check(all(1 <= r["trial"] <= len(cases) for r in steps), "unknown shape trial")
    summary = []
    records = []
    for i, (case, header, total) in enumerate(zip(cases, controls, totals, strict=True), 1):
        check(
            all(header[k] == v for k, v in asdict(case).items())
            and header["schedule"] == variable.VERSION
            and header["trial"] == i
            and total["phase"] == "candidate"
            and total["trial"] == i,
            "candidate metadata",
        )
        trace = [r for r in steps if r["trial"] == i]
        validated = law_sweep.intervals(case, trace, total)
        cells = sum(r["rows"] * r["width"] * r["batch"] for r in validated)
        summary.append(dict(recipe=case.recipe, seed=case.seed, cells=cells, **total))
        records.extend(dict(trial=i, **v) for v in validated)
    return comparison, summary, records
