"""Audit exact work and compute time for the integer Stage A shape catalogue."""

import math
from dataclasses import asdict

from graph_supply import demand, law_sweep, strata, variable

from . import delivery, sweep
from .clocks import check, close


def results(events, *, blocks=2):
    sweep.verify_dispatch(events, blocks=blocks)
    case = law_sweep.workload()
    header = delivery._one(events, "case")
    check(
        all(header[k] == v for k, v in asdict(case).items())
        and header["schedule"] == variable.VERSION,
        "shape law",
    )
    summary = delivery._one(events, "law")
    steps = intervals(case, events["shape-update"], summary)
    kernels, available = profiles(events["law-profile"])
    return (
        steps,
        [dict(**summary, device_profile="complete" if available else "NOT_MEASURED")],
        kernels,
    )


def intervals(case, trace, summary):
    steps = []
    total = work = fits = 0
    peak = 0.0
    for i, (g, r) in enumerate(zip(case.series(), trace, strict=True), 1):
        plan = law_sweep.schedule(g)
        head = bool(strata.role(g.slots[0])[1])
        check(
            all(r[k] == v for k, v in asdict(plan).items())
            and r["count"] == len(g.slots)
            and r["classification"] is head
            and r["step"] == i,
            "variable shape group",
        )
        check(
            0 <= r["loss"] < math.inf
            and 0 <= r["grad_norm"] < math.inf
            and 0 < r["seconds"] < math.inf,
            "shape measurement",
        )
        flops = (
            3
            * len(g.slots)
            * demand.forward_flops(g.rows, g.width, demand.context_size(g.rows), head, pooled=True)
        )
        check(r["flops"] == flops and close(r["mfu"], flops / (312e12 * r["seconds"])), "shape MFU")
        peak = max(peak, r["peak_gib"])
        fits += int(65 <= r["peak_gib"] <= 72)
        total += r["seconds"]
        work += flops
        steps.append(
            dict(
                step=i,
                rows=g.rows,
                width=g.width,
                batch=len(g.slots),
                head="C" if head else "R",
                peak_gib=r["peak_gib"],
                seconds=r["seconds"],
                mfu_pct=100 * r["mfu"],
            )
        )
    check(
        len(steps) == summary["steps"]
        and fits == summary["fits"]
        and peak == summary["peak_gib"]
        and close(total, summary["seconds"])
        and case.count == summary["tables"]
        and work == summary["flops"]
        and close(summary["mfu"], work / (total * 312e12))
        and close(case.count / total, summary["tables_s"])
        and summary["wall_s"] >= total,
        "shape totals",
    )
    return steps


def profiles(rows):
    """Keep host dispatch and CUDA times separate, including unavailable device traces."""
    kernels = []
    for p, (n, f) in zip(rows, ((1024, 64), (4096, 512)), strict=True):
        check((p["rows"], p["width"]) == (n, f) and p["host"] and p["backends"], "shape profiling")
        check(
            p["backends"].get("aten::_scaled_dot_product_flash_attention", 0) > 0
            and p["backends"].get("aten::_scaled_dot_product_flash_attention_backward", 0) > 0,
            "shape dispatch",
        )
        for place in ("host", "device"):
            for r in p[place]:
                check(r["calls"] > 0 and 0 < r["ms"] < math.inf, "operator times")
                kernels.append(dict(rows=n, width=f, batch=p["batch"], clock=place, **r))
    if len(rows) != 2:
        raise ValueError("two profiles required")
    return kernels, all(p["device"] for p in rows)
