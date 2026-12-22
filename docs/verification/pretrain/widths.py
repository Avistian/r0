"""Reprice the locked tables with a counterfactual 256-feature cap. CPU arithmetic only."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

from graph_supply import demand
from pretrain import forecast, plan, prepare, segments


def expense(case, group):
    policy = case.schedule(group).balanced()
    if not 0 < policy.peak_gib <= 72 or policy.batch != len(group.slots):
        raise ValueError("unqualified width comparison")
    head = bool(case.role(group.slots[0])[1])
    rows = group.rows
    work = demand.batch_forward_flops(
        rows,
        group.width,
        demand.context_size(rows),
        head,
        policy.batch,
        policy.options()["schedule"],
        profile="paper",
    )
    return 3 * work, policy.peak_gib


def examine(total, record):
    layout = plan.select(total)
    window = layout.at(record["first"])
    case = layout.case(window)
    batches = case.series()
    if window.identity(batches, **plan.POLICY) != record["shape_sha256"]:
        raise ValueError("different source shapes")
    measured = Counter()
    peak = 0.0
    boundary = 0.0
    for group in batches:
        if group.width <= 256:
            peak = max(peak, case.schedule(group).balanced().peak_gib)
            continue
        n = len(group.slots)
        old_work, _ = expense(case, group)
        # Reuse the same row count, specialist and slot order. Preserve existing
        # microbatches except where the new checkpoint policy requires a split.
        cap = case.capacity(group.rows, 256)
        pieces = [
            replace(group, width=256, slots=group.slots[i : i + cap]) for i in range(0, n, cap)
        ]
        costs = [expense(case, p) for p in pieces]
        new_work = sum(x for x, _ in costs)
        memory = max(m for _, m in costs)
        peak = max(peak, memory)
        measured.update(
            changed=n,
            long_changed=n * (group.rows > 25000),
            extra_batches=len(pieces) - 1,
            repacked=n * (len(pieces) > 1),
            saved_cells=n * group.rows * (group.width - 256),
            saved_flops=old_work - new_work,
        )
        if (group.rows, group.width) == (60000, 512):
            measured.update(exact_old=old_work, exact_new=new_work)
            boundary = max(boundary, memory)
    if measured["exact_old"] != record["exact_flops"]:
        raise ValueError("unmatched exact-shape work")
    return measured, peak, boundary


def price_rows(rows):
    costs = Counter()
    for row in rows:
        costs.update(forecast.calibrations()[row["stage"]].price(row))
    return dict(
        base_usd=costs["base_usd"],
        maximum_usd=str(segments.maximum(segments.partition(rows))),
    )


def summarize(rows, data):
    capped, anchors, scaled = [], [], []
    results = Counter()
    peak = boundary = 0.0
    for old, (delta, memory, at_cap) in zip(rows, data, strict=True):
        peak = max(peak, memory)
        boundary = max(boundary, at_cap)
        results.update(delta)
        results.update({k: old[k] for k in ("tables", "flops", "cells")})
        work = old["flops"] - delta["saved_flops"]
        ordinary = work - delta["exact_new"]
        anchors.append(dict(old, flops=ordinary + old["exact_flops"]))
        capped.append(dict(old, flops=work, exact=0, exact_flops=0))
        # For this sensitivity, use the measured 512 time scaled by the
        # paired FLOP ratio at 60k. Only the time charge is fractional.
        equivalent = 0
        if old["exact"]:
            equivalent = old["exact"] * delta["exact_new"] / old["exact_flops"]
        scaled.append(dict(old, flops=work, exact=equivalent, exact_flops=delta["exact_new"]))
    return dict(
        **results,
        predicted_peak_256_gib=peak,
        predicted_boundary_256_gib=boundary,
        original=price_rows(rows),
        keep_anchors=price_rows(anchors),
        hard_256=price_rows(capped),
        proportional_256=price_rows(scaled),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=int, choices=plan.TOTALS, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    rows = prepare.read(args.schedule / "windows.jsonl", args.tables)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = pool.map(examine, repeat(args.tables), rows, chunksize=4)
        print(json.dumps(summarize(rows, data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
