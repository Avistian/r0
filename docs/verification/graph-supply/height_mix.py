"""Expand the proposed Stage A shapes with predeclared extra long-table mass.

This is a plan sensitivity study. It never submits jobs or uses learner results
to select or resize individual proposals. Every rate is in basis points.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from graph_supply import curriculum, observation, size_law
from graph_supply_audit import curriculum as audit
from graph_supply_audit import window_budget
from height_cost import check, heights, write

RATES = (0, 100, 250, 500, 1000)
QUOTAS = (
    "index",
    "stage",
    "first",
    "seed",
    "tables",
    "workers",
    "equal",
    "classification",
    "regression",
    "binary",
    "rare",
)
SUMS = (
    "tables",
    "groups",
    "rows",
    "features",
    "cells",
    "flops",
    "rows_ge_1024",
    "rows_ge_2048",
    "width_ge_128",
    "width_512",
    "rows_ge_2048_width_ge_256",
    "recompute_tables",
    "estimated_under_65",
    "estimated_above_72",
    "difficult_equal",
)


def law(basis_points):
    check(type(basis_points) is int and basis_points in RATES, "unexpected rate")
    frac = basis_points / 10000
    base = size_law.heights(observation.RECIPE, 4096)
    high = heights(np.arange(4097), 1024)
    p = (1 - frac) * base + frac * high
    check(
        (p >= 0).all() and not p[:128].any() and abs(p.sum() - 1) < 1e-12, "invalid probabilities"
    )

    def only_a(recipe, cap):
        check(recipe == observation.RECIPE and cap == 4096, "changes apply to stage A only")
        return p.copy()

    return only_a


def compare(r, orig, rate):
    check(all(r[k] == orig[k] for k in QUOTAS), "changed role or seed inventory")
    check(rate or r == orig, "zero rate did not reproduce complete baseline")
    check(
        128 <= r["max_rows"] <= 4096 and r["max_width"] <= 512 and r["estimated_above_72"] == 0,
        "outside Stage A envelope",
    )


def run(folder, out):
    original = window_budget.inventory(folder)["A"]
    layout = curriculum.Layout((49057200, 822400, 120400), seed=3670001)
    chains = [c for c in layout.chains(3, later_width=3) if c[0].stage == "A"]
    out.mkdir()
    stats = []
    for rate in RATES:
        rows = []
        with patch.object(size_law, "heights", law(rate)):
            for idx, chain in enumerate(chains):
                if idx % 50 == 0:
                    print(
                        f"stage=shape_planning extra_bp={rate} chains={idx}/{len(chains)}",
                        flush=True,
                    )
                for r in audit.measure_chain(chain, recipe=observation.RECIPE):
                    compare(r, original[len(rows)], rate)
                    rows.append(r)
        check(len(rows) == len(original), "incomplete window coverage")
        content = b"".join((json.dumps(r, allow_nan=False) + "\n").encode() for r in rows)
        with (out / f"extra-{rate}.jsonl").open("xb") as f:
            f.write(content)
        stats.append(
            dict(
                extra_bp=rate,
                sha256=hashlib.sha256(content).hexdigest(),
                **{k: sum(r[k] for r in rows) for k in SUMS},
                largest_page=max(r["max_page_bytes"] for r in rows),
                peak_gib=max(r["max_estimated_gib"] for r in rows),
            )
        )
        print(stats[-1], flush=True)
    write(out, "length-plans", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.plan, args.out)
