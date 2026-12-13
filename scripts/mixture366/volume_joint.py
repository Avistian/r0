"""Measure the 1,200-attempt denominator independently using the unpooled addresses."""

import argparse
from pathlib import Path

import numpy as np
from allocation_audit import statistics
from core_share import role
from effective import validate
from joint_validation import checked
from report import TASKS, summary
from robust_report import metrics, save
from wide_score import ranked


def direct(rows):
    # No extra sources, selection only within each accepted task pool.
    selected = []
    for t, count in zip(TASKS, (672, 336), strict=True):
        selected.extend(ranked(rows, t)[:count])
    return sorted(selected, key=lambda r: r["address"])


def review(rows, a, b):
    if len(rows) != 1200 or sum(r["task"] == TASKS[0] for r in rows) != 800:
        raise ValueError("unmatched proposal denominator")
    selected = direct(rows)
    ids = {r["identity"] for r in selected}
    records = [dict(r, delivered=r["identity"] in ids) for r in rows]
    validate(records)
    counts = summary(records)
    groups = np.bincount([role(r) for r in selected], minlength=3).tolist()
    result = dict(counts=counts, shares=groups, **statistics(selected))
    if len(selected) < 1000:
        return dict(**result, passed=False)
    report = metrics(dict(native=b, policy=selected), a)["policy"]
    result.update(after=report["after"], sensitivity=report["sensitivity"])
    result["passed"] = (
        counts["clf_pass"] >= 720
        and counts["weak"] <= 24
        and all(
            min(report["after"][t]["coverage"], report["sensitivity"][t]["q10"]) >= limit
            for t, limit in zip(TASKS, (0.85, 0.80), strict=True)
        )
    )
    result["strict_shares"] = groups[0] >= 504 and groups[2] >= 404
    return result


def run(o, w, j):
    root = o / f"bank{j}"
    offsets, panels, raw = checked(root, w, j)
    for seed, (a, b) in zip(offsets, panels, strict=True):
        start = offsets[seed] + 6000
        pool = [r for r in raw["breadth"] if start <= r["address"] < start + 1200]
        report = review(pool, a, b)
        save(root / f"{seed}-volume.json", report)
        print(seed, report["counts"]["delivered"], report["shares"], report["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int)
    args = p.parse_args()
    run(args.out, args.numeric, args.block)
