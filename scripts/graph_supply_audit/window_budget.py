"""What if every expensive shape window costs more but cheaper ones do not save time?

This sensitivity uses the 50M C128M6 inventory. Per window, charge the
largest increase in groups, cells or useful work per table relative to
the appropriate A100 trial. Include a separate worker-service stress and
a uniform time stress. None of these projections authorize training.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from graph_supply.curriculum import Layout

from . import curriculum, envelope, mask_projection, report, training_cost, worker_cost

PLAN = "75d4c8dce7114f9a5b35ab2985dd819740e0eebdb997bef6d44f8a92c6220df0"
WORK = ("tables", "groups", "cells", "flops")


def inventory(root):
    raw = (root / "windows.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError("unrecognized C128M6 plan digest")
    windows = list(map(json.loads, raw.splitlines()))
    with (root / "schedule.csv").open() as f:
        summary = list(csv.DictReader(f))
    layout = Layout(mask_projection.inventory(summary), seed=3670001)
    for check, actual in zip(curriculum.summarize(layout, windows), summary, strict=True):
        if any(str(v) != actual[k] for k, v in check.items() if k != "max_estimated_gib"):
            raise ValueError("wrong planned window totals")
        if not math.isclose(
            check["max_estimated_gib"], float(actual["max_estimated_gib"]), rel_tol=1e-8
        ):
            raise ValueError("wrong memory estimate")
    return {stage: [r for r in windows if r["stage"] == stage] for stage in "ABC"}


def relative(window, trial):
    for row in (window, trial):
        if any(type(row[k]) is not int or row[k] <= 0 for k in WORK):
            raise ValueError("invalid trial or window work")
    return max(window[k] * trial["tables"] / (trial[k] * window["tables"]) for k in WORK)


def estimate(m, trial, windows, *, mode, slowdown):
    """Apply one charge for each window and one startup per actual session."""
    if not windows or trial["tables"] != m.tables or not 0 <= slowdown <= 1:
        raise ValueError("invalid trial or slowdown")
    unit = max(m.seconds / m.tables, 1 / m.ceiling) * (1 + slowdown)
    weights = [relative(w, trial) for w in windows]
    durations = [w["tables"] * v * unit for w, v in zip(windows, weights, strict=True)]
    span = 3 if mode == "triple-A" and m.stage == "A" else 1
    chains = (sum(durations[i : i + span]) for i in range(0, len(windows), span))
    sessions, startup, refill = envelope.account(m, chains, mode=mode)
    work_s = sum(durations)
    paid_s = work_s + startup + refill
    rate = training_cost.unit_price(m.cores, m.memory_gib)
    n = sum(w["tables"] for w in windows)
    return dict(
        stage=m.stage,
        cores=m.cores,
        mode=mode,
        slowdown_pct=slowdown * 100,
        tables=n,
        windows=len(windows),
        median_weight=median(weights),
        p95_weight=sorted(weights)[math.ceil(0.95 * len(weights)) - 1],
        max_weight=max(weights),
        charged_ratio=work_s / (n * unit),
        sessions=sessions,
        setup_s=startup,
        refill_s=refill,
        work_s=work_s,
        paid_hours=paid_s / 3600,
        net_tables_s=n / paid_s,
        price=paid_s * rate / (1 - training_cost.RESERVE),
    )


def net_floor(m, tables, limit, later_price):
    """Minimum realized Stage A rate over all paid seconds, including setup."""
    if m.stage != "A" or not 0 < limit < math.inf or not 0 <= later_price < math.inf:
        raise ValueError("invalid stage allowance")
    remaining = (limit - later_price) * (1 - training_cost.RESERVE)
    if remaining <= 0:
        return None
    return tables * training_cost.unit_price(m.cores, m.memory_gib) / remaining


def inputs(root):
    records = training_cost._index(root, "variable")
    records.update(training_cost._index(root, "linked-summary"))
    stages = [
        envelope.linked_measurement(root),
        *(m for m in envelope.load(root) if m.stage != "A"),
    ]
    if [m.stage for m in stages] != list("ABC"):
        raise ValueError("wrong production trials")
    trials = {}
    for m in stages:
        row = {k: int(records[m.phase][k]) for k in WORK}
        if row["tables"] != m.tables or row["flops"] / m.tables / 1e9 != m.gflops:
            raise ValueError("unmatched measurement counts")
        trials[m.stage] = row
    return stages, trials


def build(audit, layout, out, *, controls=None):
    windows = inventory(layout)
    stages, trials = inputs(audit)
    if controls is None:
        factors = {"no_surcharge": 1.0}
    else:
        with (controls / "cycle-controls.csv").open() as f:
            costs = {
                r["trial"]: dict(
                    cpu_s=float(r["cpu_s"]),
                    service_s=float(r["service_s"]),
                    delivered=int(r["delivered"]),
                )
                for r in csv.DictReader(f)
            }
        if set(costs) != {"control", "original", "replay"}:
            raise ValueError("missing CPU control")
        factors = {
            "local_proxy": max(
                mask_projection.surcharge(costs["control"], costs[k])
                for k in ("original", "replay")
            )
        }
    factors["worker_stress"] = max(1.2, *factors.values())
    first, *later = stages
    totals, details = [], []
    for label, factor in factors.items():
        for cores in (56, 48):
            a_model = worker_cost.resize(first, cores, factor)
            for mode in ("refill", "triple-A"):
                for extra in (0, 0.1, 0.2):
                    rows = [
                        estimate(m, trials[m.stage], windows[m.stage], mode=mode, slowdown=extra)
                        for m in [a_model, *later]
                    ]
                    details.extend(dict(sensitivity=label, cores_a=cores, **r) for r in rows)
                    a, b, c = rows
                    later_price = b["price"] + c["price"]
                    total = a["price"] + later_price
                    totals.append(
                        dict(
                            measured=False,
                            sensitivity=label,
                            cores_a=cores,
                            mode=mode,
                            slowdown_pct=extra * 100,
                            worker_time_factor=factor,
                            paid_hours=sum(r["paid_hours"] for r in rows),
                            a_usd=a["price"],
                            b_usd=b["price"],
                            c_usd=c["price"],
                            total_usd=total,
                            margin_900=900 - total,
                            margin_1250=1250 - total,
                            modeled_net_a_tables_s=a["net_tables_s"],
                            minimum_net_a_tables_s_900=net_floor(
                                a_model, a["tables"], 900, later_price
                            ),
                            minimum_net_a_tables_s_1250=net_floor(
                                a_model, a["tables"], 1250, later_price
                            ),
                        )
                    )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "window-stress", totals)
    report._write(out, "window-stage-costs", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "layout", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--controls", type=Path)
    build(**vars(p.parse_args()))
