"""Measure regression difficulty before response substitution on matched ordinary inputs."""

import argparse
import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from concentrated import load
from effective import write_csv
from measure import scores
from paired_breadth import decisions
from paired_report import csv_rows
from response import native

from r0.modules.generation import TrainingMixture


def tally(rows):
    if len({r["address"] for r in rows}) != len(rows) or any(
        r["delivered"] > r["accepted"]
        or not math.isfinite(r["score"])
        or not math.isfinite(r["native"])
        for r in rows
    ):
        raise ValueError("invalid regression records")
    hard = [r for r in rows if r["score"] < 0.15]
    return dict(
        n=len(rows),
        native_hard=sum(r["native"] < 0.15 for r in rows),
        lost=sum(r["native"] < 0.15 <= r["score"] for r in rows),
        added=sum(r["score"] < 0.15 <= r["native"] for r in rows),
        hard=len(hard),
        accepted=sum(int(r["accepted"]) for r in rows),
        accepted_hard=sum(int(r["accepted"]) for r in hard),
        delivered=sum(int(r["delivered"]) for r in rows),
        delivered_hard=sum(int(r["delivered"]) for r in hard),
    )


def original(job):
    root, r = job
    i = r["address"]
    info, x, y = native(root, i)
    if info["sha256"] != r["sha256"]:
        raise ValueError("source changed")
    t = TrainingMixture("reference", core="official").observe(i, x, y)
    value = scores(t.x, t.y, t.context, False)["gbdt"]
    if r["operation"] == "native" and (
        t.identity != r["identity"] or not math.isclose(value, r["scores"]["gbdt"], abs_tol=1e-10)
    ):
        raise ValueError("native replay changed")
    return dict(
        address=i,
        family=r["family"],
        operation=r["operation"],
        native=value,
        score=r["scores"]["gbdt"],
        accepted=int(r["accepted"]),
        delivered=int(r["delivered"]),
    )


def run(o, out, workers):
    out.mkdir()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j in range(48, 64):
            base, wide, shape = load(o, j)
            folder = o / f"paired{j}"
            rows = decisions(base + wide + shape, csv_rows(folder / "primary-delivery.csv"))
            ordinary = [r for r in rows[: len(base)] if r["task"] == "regression"]
            extra = [r for r in rows[len(base) :] if r["task"] == "regression"]
            if (
                len(ordinary) != 360
                or len(extra) != 16
                or sum(r["operation"] == "native" for r in ordinary) != 245
            ):
                raise ValueError("changed regression inventory")
            records = list(pool.map(original, [(o / f"bank{j}", r) for r in ordinary], chunksize=8))
            write_csv(out / f"ordinary{j}.csv", records)
            total = tally(records)
            supplements = sum(r["delivered"] and r["scores"]["gbdt"] < 0.15 for r in extra)
            if (
                total["delivered_hard"] + supplements
                != json.loads((folder / "stats.json").read_bytes())["primary"]["hard"]
            ):
                raise ValueError("unmatched hard count")
            groups = {"ordinary": records, "first50": records[:50]}
            for operation in ("native", "curved"):
                groups[operation] = [r for r in records if r["operation"] == operation]
            for name, group in groups.items():
                results.append(dict(block=j, group=name, **tally(group)))
            print(j, flush=True)
    write_csv(out / "regression.csv", results)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.out, args.workers)
