"""Reproduce the two medium challengers' gains from two classroom CSVs.

Run with Python 3.10 or later. Only --intervals requires NumPy.
This exercise estimates quality. The experiment also checks memory and training health.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

TASKS = {"binary": 29, "multiclass": 7, "regression": 12}
SEEDS = (36701, 36702)
MODELS = ("tabicl", "axial", "latent-row")
FIXED = (
    "number",
    "task",
    "features",
    "context",
    "queries",
    "categorical",
    "missing",
    "imbalanced",
    "simple",
)


def panel(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if (
        [r["number"] for r in rows] != [str(i) for i in range(1, 49)]
        or Counter(r["task"] for r in rows) != TASKS
        or reader.fieldnames != [*FIXED, *(f"{a}_{s}" for a in MODELS for s in SEEDS)]
    ):
        raise ValueError("use 48 ordered datasets and both seeds from each medium model")
    return rows


def skill(row, model, seed):
    baseline, error = float(row["simple"]), float(row[f"{model}_{seed}"])
    if min(baseline, error) < 0 or not math.isfinite(baseline + error):
        raise ValueError("invalid error")
    return (baseline - error) / (baseline + error) if baseline + error else 0.0


def subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def bootstrap_intervals(lead, groups):
    """Resample whole datasets within task. Each sampled item already contains both seeds."""
    import numpy as np

    rng = np.random.default_rng(36709)
    means = []
    for ids in groups.values():
        addresses = rng.choice(ids, size=(10000, len(ids)), replace=True)
        means.append(np.asarray(lead)[addresses].mean(axis=1))
    bootstrap = np.mean(means, axis=0)
    # The extension specified two challengers and two looks at the medium comparison.
    return dict(
        ci95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        ci9875=np.percentile(bootstrap, [0.625, 99.375]).tolist(),
    )


def read(earlier, later, *, intervals=False):
    first, last = panel(earlier), panel(later)
    if any(a[k] != b[k] for a, b in zip(first, last, strict=True) for k in FIXED):
        raise ValueError("expected paired datasets, contexts, queries and baselines")
    groups = {t: [i for i, r in enumerate(first) if r["task"] == t] for t in TASKS}

    def average(values, omit=None):
        # Even when one dataset is left out, its task still receives one third.
        return fmean(fmean(values[i] for i in ids if i != omit) for ids in groups.values())

    def scores(rows, model, seeds=SEEDS):
        return [fmean(skill(r, model, s) for s in seeds) for r in rows]

    result = {}
    for model in MODELS[1:]:
        before, after = scores(first, model), scores(last, model)
        lead = subtract(after, scores(last, "tabicl"))
        previous_lead = subtract(before, scores(first, "tabicl"))
        reduced = {i + 1: average(lead, i) for i in range(48)}
        report = dict(
            score=average(after),
            gain=average(subtract(after, before)),
            lead=average(lead),
            change_in_lead=average(subtract(lead, previous_lead)),
            seed_leads=[
                average(subtract(scores(last, model, [s]), scores(last, "tabicl", [s])))
                for s in SEEDS
            ],
            low=min(reduced.items(), key=lambda pair: pair[1]),
            high=max(reduced.items(), key=lambda pair: pair[1]),
            reversals=sum(x * average(lead) < 0 for x in reduced.values()),
        )
        if intervals:
            report.update(bootstrap_intervals(lead, groups))
        result[model] = report
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("earlier", type=Path)
    cli.add_argument("later", type=Path)
    cli.add_argument(
        "--intervals",
        action="store_true",
        help="also calculate the 95% and 98.75% lead intervals with NumPy",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            read(args.earlier, args.later, intervals=args.intervals), indent=2, allow_nan=False
        )
    )
