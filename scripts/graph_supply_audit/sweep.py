"""Cross-check dispatch, per-shape calibration, measured work and the full interval."""

import math
from collections import defaultdict
from dataclasses import asdict, fields

from graph_supply import demand, step_schedule, step_sweep, step_training

from . import delivery
from .clocks import check, close, device_span


def _plan(row):
    cls = step_schedule.FirstBlock if "checkpoint_first" in row else step_schedule.Plan
    return cls(**{f.name: row[f.name] for f in fields(cls)})


def verify_dispatch(events, *, blocks=2):
    check(len(events["dispatch"]) == len(events["warmup"]) == 2, "two heads")
    for cls, w, r in zip((True, False), events["warmup"], events["dispatch"], strict=True):
        check(w["classification"] is cls and r["classification"] is cls, "dispatch head")
        check(
            w["compiled_blocks"] == blocks and all(count > 0 for count in r["records"].values()),
            "compilation",
        )
        step_training.verify(r["records"])


def results(phase, events):
    verify_dispatch(events)
    trials = defaultdict(list)
    for row in events["calibration"]:
        key = (row["rows"], row["width"])
        trials[key].append(row)
    shapes = step_sweep.shapes()
    if phase == "gate":
        check(not trials, "unexpected new calibration")
        selected = [step_schedule.measured(*shape) for shape in shapes]
    else:
        check(list(trials) == list(shapes), "calibrated shapes")
        selected = []
    for i, shape in enumerate(trials):
        expected = step_schedule.select(*shape)
        eligible = []
        for r in trials[shape]:
            check(
                r["classification"] is (i % 2 == 0) and _plan(r) == expected, "calibration sequence"
            )
            if r["status"] == "oom":
                check(r["reason"], "missing OOM details")
                expected = expected.smaller()
            else:
                check(
                    r["status"] == "complete" and r["count"] == expected.batch and r["seconds"] > 0,
                    "calibration result",
                )
                if r["peak_gib"] <= 72:
                    eligible.append(r)
                expected = expected.adjust(r["peak_gib"])
        check(eligible, "no safe peak")
        selected.append(_plan(max(eligible, key=lambda x: x["peak_gib"])))
    totals = delivery._one(events, "sweep")
    steps = events["step"]
    elapsed = work = tables = 0
    peak = 0
    out = []
    for i, r in enumerate(steps):
        pos = i % len(selected)
        p = selected[pos]
        cls = pos % 2 == 0
        check(
            _plan(r) == p
            and r["step"] == i + 1
            and r["classification"] is cls
            and r["count"] == p.batch,
            "sweep order",
        )
        check(
            all(0 <= r[k] < math.inf for k in ("loss", "grad_norm", "peak_gib"))
            and r["seconds"] > 0,
            "measurement",
        )
        if phase == "gate":
            work_i = 3 * demand.batch_forward_flops(
                p.rows, p.width, demand.context_size(p.rows), cls, p.batch, p.options()["schedule"]
            )
        else:
            work_i = (
                3
                * p.batch
                * demand.forward_flops(
                    p.rows, p.width, demand.context_size(p.rows), cls, pooled=True
                )
            )
        check(
            work_i == r["flops"] and close(work_i / (r["seconds"] * 312e12), r["mfu"]), "sweep work"
        )
        elapsed += r["seconds"]
        tables += p.batch
        work += work_i
        peak = max(peak, r["peak_gib"])
        out.append(
            dict(
                phase=phase,
                step=i + 1,
                **dict({"checkpoint_first": False}, **asdict(p)),
                classification=cls,
                seconds=r["seconds"],
                **device_span([r], r["seconds"]),
                peak_gib=r["peak_gib"],
                mfu_pct=100 * r["mfu"],
                loss=r["loss"],
                grad_norm=r["grad_norm"],
            )
        )
    check(
        elapsed >= 120 and len(steps) >= len(shapes) and close(totals["seconds"], elapsed),
        "timing window",
    )
    mfu = work / (312e12 * elapsed)
    check(
        totals["tables"] == tables
        and totals["flops"] == work
        and totals["steps"] == len(steps)
        and close(totals["mfu"], mfu),
        "sweep total",
    )
    return out, dict(
        phase=phase,
        steps=len(steps),
        seconds=elapsed,
        **device_span(steps, elapsed, required=totals.get("recorded_spans", False)),
        peak_gib=peak,
        tables=tables,
        mfu_pct=100 * mfu,
        passes=mfu >= 0.3 and peak <= 72,
        oom=sum(r["status"] == "oom" for r in events["calibration"]),
        cold_s=delivery._one(events, "cold")["seconds"],
    )
