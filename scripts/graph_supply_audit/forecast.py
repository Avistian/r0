"""Cost projection for three stages, calibrated on resident sizes and linear in dollars.

All projections are conditional on feeder supply. CPU cores and GiB are charged
throughout the run. No cloud access or spend authorization is used here.
"""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from graph_supply import demand, sizes

from . import report, size_law

SPLIT = (0.8, 0.14, 0.06)
TARGET = 50_000_000


@dataclass(frozen=True)
class Stage:
    rows: int
    forward: float
    seconds: float
    mfu: float


def bins(probabilities, edges, centers):
    if len(edges) != len(centers):
        raise ValueError("unmatched bins")
    low = 1
    for high, center in zip(edges, centers, strict=True):
        if low >= len(probabilities):
            break
        points = np.arange(low, min(high + 1, len(probabilities)))
        points = points[probabilities[points] > 0]
        weights = probabilities[points]
        if weights.sum() > 0:
            yield center, points, weights
        low = high + 1


def calibrate(recipe, cap, table):
    widths = list(bins(size_law.widths(recipe), (8, 16, 32, 64, 128, 256, 512), sizes.WIDTHS))
    rows = bins(
        size_law.heights(recipe, cap),
        (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 25000, 45000, 60000),
        sizes.SHORT + sizes.LONG,
    )
    forward = seconds = weight = 0.0
    share = 0.6667 if cap == 4096 else 0.675
    for height, n, p in rows:
        for column, f, q in widths:
            for head, frequency in ((True, share), (False, 1 - share)):
                sample = table.get((height, column, head))
                if not sample or sample["status"] != "complete":
                    why = "missing" if not sample else sample["status"]
                    raise ValueError(
                        f"{why} compute calibration for {height} x {column}, classification={head}"
                    )
                mfu = float(sample["mfu"])
                if not 0 < mfu <= 1:
                    raise ValueError("invalid MFU")
                flops = size_law.work(n, p, f, q, head) * frequency
                forward += flops
                seconds += 3 * flops / (mfu * demand.PEAK)
                weight += p.sum() * q.sum() * frequency
    if not math.isclose(weight, 1):
        raise ValueError("missing probability mass")
    return Stage(cap, forward, seconds, 3 * forward / (seconds * demand.PEAK))


def estimate(stages, budget, *, cores, ram, reserve=0.1):
    if (
        type(cores) is not int
        or not 1 <= cores <= 64
        or not 1 <= ram <= 128
        or not 0 <= reserve < 1
        or not 0 < budget < math.inf
    ):
        raise ValueError("invalid cost configuration")
    if tuple(s.rows for s in stages) != demand.STAGES or any(
        not 0 < s.seconds < math.inf for s in stages
    ):
        raise ValueError("invalid stages")
    price = 0.000747 + 0.0000131 * cores + 0.00000222 * ram
    active = budget * (1 - reserve) / price
    counts = [int(active * part / s.seconds) for s, part in zip(stages, SPLIT, strict=True)]
    total = sum(counts)
    equal = round(counts[0] * 0.065)
    # Independent hypothetical lower bound. Only graph_scm can be shared.
    graphs = sum((n + 3) // 4 for n in (counts[0] - equal, *counts[1:]))
    # Current scheduler reuses typed binary graphs in Stage A only.
    typed = round(counts[0] * 0.295)
    maximum = (
        sum(share / s.seconds for share, s in zip(SPLIT, stages, strict=True))
        / price
        * (1 - reserve)
    )
    return dict(
        cores=cores,
        ram_gib=ram,
        budget=budget,
        reserve=reserve,
        hourly=price * 3600,
        tables_4096=counts[0],
        tables_25000=counts[1],
        tables_60000=counts[2],
        tables=total,
        equal=equal,
        minimum_graphs=graphs,
        min_distinct_sources=graphs + equal,
        max_distinct_sources=total,
        typed_only_minimum_graphs=total - equal - typed + (typed + 3) // 4,
        modeled_usd_for_50m=TARGET / maximum,
        compute_fits=total >= TARGET,
    )


def read(path):
    table = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (int(r["rows"]), int(r["width"]), r["classification"] == "True")
            if key in table:
                old = table[key]
                if (
                    old["status"] != "oom"
                    or r["status"] != "complete"
                    or int(old["batch"]) // 2 != int(r["batch"])
                ):
                    raise ValueError("unexpected duplicate size or retry")
            if r["classification"] not in ("True", "False"):
                raise ValueError("invalid shape identity")
            table[key] = r
    return table


def exposure(recipe, counts):
    """Table-weighted expectations, keeping track of long and wide tails."""
    width = size_law.widths(recipe)
    total = rows = above_4096 = above_25k = classification = 0.0
    for cap in demand.STAGES:
        count = counts[f"tables_{cap}"]
        height = size_law.heights(recipe, cap)
        total += count
        rows += count * float(np.arange(len(height)) @ height)
        above_4096 += count * float(height[4097:].sum())
        above_25k += count * float(height[25001:].sum())
        classification += count * (0.6667 if cap == 4096 else 0.675)
    return dict(
        rows=round(rows),
        predictor_cells=round(rows * float(np.arange(513) @ width)),
        above_4096=round(above_4096),
        above_25k=round(above_25k),
        width_ge_128=round(total * float(width[128:].sum())),
        width_ge_256=round(total * float(width[256:].sum())),
        width_512=round(total * float(width[512])),
        classification=round(classification),
        regression=round(total) - round(classification),
    )


def build(path, out):
    table = read(path)
    costs = []
    speeds = []
    seen = []
    for recipe in ("M", "L"):
        stages = [calibrate(recipe, n, table) for n in demand.STAGES]
        for s in stages:
            speeds.append(
                dict(
                    recipe=recipe,
                    cap=s.rows,
                    forward_gflop=s.forward / 1e9,
                    ms=1000 * s.seconds,
                    tables_s=1 / s.seconds,
                    mfu_pct=s.mfu * 100,
                )
            )
        for cores in (8, 16, 24, 32, 40, 64):
            for dollars in (900, 1250):
                counts = estimate(stages, dollars, cores=cores, ram=cores * 2)
                costs.append(dict(recipe=recipe, **counts))
                seen.append(
                    dict(recipe=recipe, cores=cores, budget=dollars, **exposure(recipe, counts))
                )
    out.mkdir(parents=True, exist_ok=False)
    report._write(out, "costs", costs)
    report._write(out, "sizes", speeds)
    report._write(out, "exposure", seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.shapes, args.out)
