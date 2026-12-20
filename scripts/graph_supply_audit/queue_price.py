"""What would the first 120,000 screened tasks cost at a calibrated learner rate?

Local queue durations cannot establish the bill or an MFU pass. Expose both
the forecast and an adverse host transfer assumption on the same trace.
"""

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_supply_audit import (
    contexts,
    mask_projection,
    queue_model,
    report,
    selection_cost,
    soak,
    window_budget,
    window_wait,
    worker_cost,
)


def wait(active, elapsed, loss):
    """Charge unmodeled jitter as a fraction of the final clock."""
    # Sum of scaled groups and scale times their sum can differ by roundoff.
    if active > elapsed and math.isclose(active, elapsed, rel_tol=1e-12):
        active = elapsed
    if not (0 < active <= elapsed < math.inf and 0 <= loss < 100):
        raise ValueError("invalid active time, elapsed time or wait allowance")
    return 100 * (1 - active / elapsed * (1 - loss / 100))


def load_factor(base, service, tables, floor, extra):
    """Never use a host cost below the larger of measured and proposed work."""
    if not (
        base.stage == "A"
        and tables == 120000
        and 0 < service < math.inf
        and 1 <= floor < math.inf
        and 1 <= extra < math.inf
    ):
        raise ValueError("invalid host multiplier")
    return extra * max(1.0, base.workers * tables * floor / (service * base.ceiling))


def adjust(base, service, *, workers, tables, active, elapsed, startup, loss=0):
    """Charge the binding limit once. Preserve all earlier setup costs."""
    wait(active, elapsed, loss)
    if not 0 <= startup < math.inf or type(workers) is not int:
        raise ValueError("invalid start or resources")
    if base.stage != "A" or tables != 120000 or not 0 < service < math.inf:
        raise ValueError("invalid Stage A duration")
    m = worker_cost.resize(base, workers + 3, 1)
    ceiling = min(m.ceiling, tables * workers / service)
    seconds = max(m.seconds, elapsed / (1 - loss / 100) * m.tables / tables)
    gap = max(m.packet_s - m.seconds, startup)
    return replace(m, seconds=seconds, packet_s=seconds + gap, ceiling=ceiling)


def pacing(base, tables, predicted, wait_pct):
    """Allow a warm scenario but do not grant any warm-up credit when pricing."""
    if not (0 <= wait_pct < 100 and 0 < predicted < math.inf and tables == 120000):
        raise ValueError("invalid calibration rate")
    return max(1, (1 - wait_pct / 100) * base.seconds * tables / (base.tables * predicted))


def run_queue(job, base, *, workers, factor, pace):
    policy = queue_model.Policy("wide", 96, 16, 64, 0, 96, prime=1200, release=True)
    raw = job.estimate(
        policy, factor=factor, workers=workers, chain=1, prefill=True, gpu_factor=pace
    )
    # The scheduler can omit a late speculative reply. It cannot refund it.
    service = max(raw["reference_service_s"], raw["service_s"])
    elapsed = raw["modeled_s"]
    active = job.gpu_total * pace
    startup = raw["startup_seconds"]
    # Replay of contextA2 predicts zero wait versus 0.831% observed.
    # See docs/verification/graph-supply/windows.md and variable.csv.
    # Charge one percentage point separately for unmodeled jitter.
    jitter = 1
    revised = adjust(
        base,
        service,
        workers=workers,
        tables=job.count,
        active=active,
        elapsed=elapsed,
        startup=startup,
        loss=jitter,
    )
    row = dict(
        active_s=active,
        elapsed_s=elapsed,
        startup_s=startup,
        service_s=service,
        queue_wait_pct=wait(active, elapsed, 0),
        jitter_pct=jitter,
        wait_pct=wait(active, elapsed, jitter),
        max_wait_s=raw["max_wait_s"],
        boundary_s=raw["boundary_wait_s"],
        ceiling=revised.ceiling,
    )
    return row, revised


def prices(stages, windows, trials):
    a, b, c = stages
    for extra in (0, 0.1, 0.2):

        def price(m, extra=extra):
            return window_budget.estimate(
                m, trials[m.stage], windows[m.stage], mode="triple-A", slowdown=extra
            )

        first = price(a)
        last = price(b)["price"]
        tail = price(c)["price"]
        total = first["price"] + last + tail
        smaller = first["price"] + sum(
            price(worker_cost.resize(r, r.workers + 4, 1))["price"] for r in (b, c)
        )
        yield dict(
            slowdown_pct=100 * extra,
            a_usd=first["price"],
            b_usd=last,
            c_usd=tail,
            total_usd=total,
            smaller_host_usd=smaller,
            margin_1250=1250 - total,
            net_a_tables_s=first["net_tables_s"],
            minimum_net_a_tables_s_1250=window_budget.net_floor(
                a, first["tables"], 1250, last + tail
            ),
            a_sessions=first["sessions"],
            a_setup_s=first["setup_s"],
            a_refills_s=first["refill_s"],
        )


def draws(records):
    rows = [
        {k: int(r[k]) for k in ("tables", "distinct_graphs", "reused", "equal", "max_uses")}
        for r in records
    ]
    if len(rows) != 3 or any(
        r["tables"] != 40000
        or r["equal"] != 2600
        or not 1 <= r["max_uses"] <= 4
        or r["distinct_graphs"] + r["reused"] != 37400
        or not 0 <= r["reused"] <= 3 * r["distinct_graphs"]
        for r in rows
    ):
        raise ValueError("unmatched full-window inputs")
    graphs = sum(r["distinct_graphs"] for r in rows)
    # B and C never reuse an underlying fit. Keep their counts exact.
    projected = round(49057200 * graphs / 120000) + 942800
    return dict(
        trace_graphs=graphs,
        trace_reused=112200 - graphs,
        trace_equal=7800,
        projected_graphs=projected,
        projected_reused=50000000 - 3188718 - projected,
        projected_equal=3188718,
    )


def control_floor(first, repeat, masks, inline, extra):
    """Use the highest supported surcharge, once per source of cost."""
    if not (1 <= extra < math.inf and masks):
        raise ValueError("invalid selection overhead")
    return max(
        max(
            mask_projection.surcharge(base, inline),
            extra * max(mask_projection.surcharge(base, m) for m in masks),
        )
        for base in (first, repeat)
    )


def compare_costs(controls, control, repeat, inline, extra):
    from graph_supply_audit import screened

    with (controls / "cycle-controls.csv").open() as f:
        rows = {
            r["trial"]: dict(
                trial=r["trial"],
                sha256=r["sha256"],
                delivered=int(r["delivered"]),
                cpu_s=float(r["cpu_s"]),
                service_s=float(r["service_s"]),
            )
            for r in csv.DictReader(f)
        }
    if (
        rows["control"]["sha256"] != contexts.digest(control)
        or soak.compare(control, repeat)["tables"] != 10000
    ):
        raise ValueError("unmatched first cycle")
    reference, _ = mask_projection.cycle(repeat, "C128", "control2")
    fresh, _ = mask_projection.cycle(inline, "C128M6", "inline")
    for event in soak.stream(inline):
        if event["section"] in ("attempt", "extra-attempt"):
            screened.outcome(event)
    masks = [rows["original"], rows["replay"]]
    floor = control_floor(rows["control"], reference, masks, fresh, extra)
    return floor, [{k: r[k] for k in rows["control"]} for r in (*rows.values(), reference, fresh)]


def study(audit, paths, layout, controls, control, signal, redraw, folder, out, repeat, inline):
    from graph_supply_audit import screened

    plan = layout / "windows.jsonl"
    trace = folder / "supply.jsonl.gz"
    info = json.loads((folder / "screened-receipt.json").read_text())
    if info != dict(
        version=screened.VERSION, trace=contexts.digest(trace), plan=contexts.digest(plan)
    ):
        raise ValueError("unmatched screened trace")
    windows = window_budget.inventory(layout)
    stages, trials = window_budget.inputs(audit)
    base, b, c = stages
    series = soak.validate(windows["A"][:3], 5, 96, recipe="C128M6")
    with TemporaryDirectory() as tmp:
        check = Path(tmp)
        screened.audit(series, trace, check)
        for name in ("cpu-supply.csv", "observation-census.csv", "screened-cost.csv"):
            if contexts.digest(check / name) != contexts.digest(folder / name):
                raise ValueError("unmatched local audit")
        with (check / "cpu-supply.csv").open() as f:
            counts = draws(csv.DictReader(f))

    _, coef, weights, _, gpu = window_wait.calibrate(audit, paths, control, controls)
    traces = list(window_wait.build_traces(series, trace, weights, coef, gpu))
    for w, t in zip(windows["A"][:3], traces, strict=True):
        if not math.isclose(
            sum(window_wait.useful(t, 100)) * window_wait.demand.PEAK, w["flops"], rel_tol=1e-12
        ):
            raise ValueError("wrong planned training work")
    job = queue_model.Work(traces)
    pace = pacing(base, job.count, job.gpu_total, float(gpu["wait_pct"]))
    mask, addition = selection_cost.costs(controls, signal, redraw)
    floor, comparisons = compare_costs(controls, control, repeat, inline, addition)
    net = []
    ledger = []
    for label, lower, more in (
        ("trace", 1, 1),
        ("pilot", mask * addition, 1),
        ("budget", floor, 1),
        ("cpu10", floor, 1.1),
        ("cpu20", floor, 1.2),
    ):
        factor = load_factor(base, job.service, job.count, lower, more)
        for workers in (41, 45, 47, 49, 51, 53):
            key = dict(scenario=label, cores=workers + 3)
            for mode, speed in (("warm", 1), ("charged", pace)):
                run, adjusted = run_queue(job, base, workers=workers, factor=factor, pace=speed)
                ledger.append(dict(**key, rate=mode, factor=factor, pace=speed, **run))
                if mode == "charged":
                    net.extend(dict(**key, **r) for r in prices((adjusted, b, c), windows, trials))

    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "queue-controls", comparisons)
    report._write(out, "queue-rates", ledger)
    report._write(out, "queue-price", net)
    report._write(
        out,
        "queue-inputs",
        [
            dict(
                measured=False,
                **info,
                **counts,
                control=contexts.digest(control),
                service=job.service,
                mask=mask,
                addition=addition,
                floor=floor,
                pace=pace,
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "audit",
        "layout",
        "controls",
        "control",
        "signal",
        "redraw",
        "folder",
        "out",
        "repeat",
        "inline",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--paths", type=Path, required=True, nargs=3)
    study(**vars(p.parse_args()))
