"""Reproduce the shape-only selection of one small timing sample per proposed stage."""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

from rehearsal import candidate, height

from . import curriculum, policy

FIRST = 3688001
DRAWS = 128
TAILS = {"A": ("over_2048",), "B": ("over_10000",), "C": ("over_25000", "over_50000")}


def distance(stage, reference, sample):
    """RMS relative discrepancy at 1/50 exposure, with equal weight per statistic."""
    keys = ("rows", "features", "cells", "medium_flops", *TAILS[stage])
    targets = [float(reference[k]) / 50 for k in keys]
    if not all(0 < x < math.inf for x in targets):
        raise ValueError("invalid shape reference")
    return math.sqrt(
        sum((sample[k] / v - 1) ** 2 for k, v in zip(keys, targets, strict=True)) / len(keys)
    )


def select(reference):
    stage = reference["stage"]
    index = "ABC".index(stage)
    total = candidate.COUNTS[index]
    s, count, chosen, _ = policy.SPLIT["split-" + stage.lower()]
    if (
        reference["arm"] != candidate.VERSION
        or int(reference["tables"]) != total
        or s != stage
        or count * 50 != total
    ):
        raise ValueError("different projection")
    source = curriculum.trial(stage, "current").cases[0]
    start = FIRST + 200 * index

    def score(seed):
        c = replace(source, count=count, seed=seed)
        r = height.summarize("preview", [(c, c.series())])
        return distance(stage, reference, r), seed, r

    delta, seed, r = min(score(seed) for seed in range(start, start + DRAWS))
    approved = policy.trial("split-" + stage.lower())
    case = approved.cases[0]
    if seed != chosen or r != height.summarize("preview", [(case, approved.groups)]):
        raise ValueError("different short-check inventory")
    return dict(seed=seed, relative_rms=delta, **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.inventory.open() as f:
        rows = list(csv.DictReader(f))
    if [r["stage"] for r in rows] != list("ABC"):
        raise ValueError("missing stage")
    selected = [select(row) for row in rows]
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=selected[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)


if __name__ == "__main__":
    main()
