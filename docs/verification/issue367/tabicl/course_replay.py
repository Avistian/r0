"""Reproduce the mixture decision from dataset errors alone. Requires only NumPy."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

NAMES = ("10000", "typed", "blend", "more", "pair", "search")
TASKS = {"binary": 29, "multiclass": 7, "regression": 12}
LABELS = {
    "10000": "Original equal",
    "typed": "All new graphs",
    "blend": "Matched equal",
    "more": "Matched Native",
    "pair": "Matched History + Nine",
    "search": "Challenger",
}


def errors(raw):
    """Read one row per dataset. Keep both training seeds together."""
    lines = list(csv.reader(io.StringIO(raw.decode("ascii")), strict=True))
    if len(lines) != 49:
        raise ValueError("the panel must have 48 rows and a header")
    header, *records = lines
    names = [name for name in NAMES if name + "_a" in header]
    columns = [f"{name}_{letter}" for name in names for letter in "ab"]
    if (
        "10000" not in names
        or header != ["number", "task", "constant", "tree", "released", *columns]
        or any(len(row) != len(header) for row in records)
        or [row[0] for row in records] != [str(i + 1) for i in range(48)]
        or Counter(row[1] for row in records) != TASKS
    ):
        raise ValueError("incorrect tasks or unpaired model columns")
    losses = np.asarray([row[2:] for row in records], dtype=np.float64)
    if not np.isfinite(losses).all() or losses.min() < 0:
        raise ValueError("expected finite nonnegative errors")
    constant, measured = losses[:, :1], losses[:, 1:]
    total = constant + measured
    if not np.isfinite(total).all():
        raise ValueError("losses outside the supported range")
    skill = np.divide(constant - measured, total, out=np.zeros_like(total), where=total > 0)
    # First two columns are the two fixed references. Shape the rest as dataset × recipe × seed.
    return (
        names,
        np.array([row[1] for row in records]),
        skill[:, :2],
        skill[:, 2:].reshape(48, -1, 2),
    )


def evaluate(trial, names):
    """Trial axes are task, recipe and seed. Stable sorting prefers the original on ties."""
    per_seed = trial.mean(axis=0)
    by_task = trial.mean(axis=2)
    ranking = sorted(
        range(len(names)),
        key=lambda j: (-per_seed[j].mean(), -per_seed[j].min()),
    )
    scores = {}
    for j in ranking:
        losses = by_task[:, j] - by_task[:, 0]
        scores[names[j]] = dict(
            mean=float(per_seed[j].mean()),
            seeds=per_seed[j].tolist(),
            tasks=dict(zip(TASKS, by_task[:, j].tolist(), strict=True)),
            rejected=[t for t, d in zip(TASKS, losses, strict=True) if d < -0.02 - 1e-14],
        )
    choice = next(name for name, result in scores.items() if not result["rejected"])
    return scores, choice


def choices(trials, names):
    """Count eligible wins across paired replicates without treating seeds as extra datasets."""
    gaps = (trials - trials[:, :, :1, :]).mean(axis=3)
    allowed = (gaps >= -0.02 - 1e-14).all(axis=1)
    per_seed = trials.mean(axis=1)
    averages = np.where(allowed, per_seed.mean(axis=2), -np.inf)
    tied = averages == averages.max(axis=1, keepdims=True)
    pick = np.where(tied, per_seed.min(axis=2), -np.inf).argmax(axis=1)
    return dict(Counter(names[j] for j in pick))


def replicates(tasks, values):
    rng = np.random.default_rng(36709)
    omit, bootstrap = [], []
    for task in TASKS:
        matched = values[tasks == task]
        # Draw as many datasets as the original stratum contained.
        ids = rng.integers(len(matched), size=(10000, len(matched)))
        bootstrap.append(matched[ids].mean(axis=1))
        omit.append(
            np.stack([values[(tasks == task) & (np.arange(48) != i)].mean(0) for i in range(48)])
        )
    return np.stack(omit, axis=1), np.stack(bootstrap, axis=1)


def analyze(raw):
    names, tasks, reference, values = errors(raw)
    original = np.stack([values[tasks == k].mean(0) for k in TASKS])
    targets = np.mean([reference[tasks == k].mean(0) for k in TASKS], axis=0)
    scores, choice = evaluate(original, names)
    omit, bootstrap = replicates(tasks, values)
    estimates = bootstrap.mean(axis=(1, 3))
    pairs = []
    tail = 0.025 / 15
    for high, low in combinations(scores, 2):
        i, j = names.index(high), names.index(low)
        samples = estimates[:, i] - estimates[:, j]
        low95, high95, lower, upper = np.quantile(samples, [0.025, 0.975, tail, 1 - tail])
        change = (original[:, i] - original[:, j]).mean(axis=0)
        pairs.append(
            dict(
                higher=high,
                lower=low,
                mean=float(change.mean()),
                seeds=change.tolist(),
                interval=[float(low95), float(high95)],
                simultaneous=[float(lower), float(upper)],
                passed=bool(change.min() > 0 and lower > 0),
            )
        )
    clear = (
        len(names) == 6
        and choice == next(iter(scores))
        and all(row["passed"] for row in pairs if row["higher"] == choice)
    )
    return dict(
        errors_sha256=hashlib.sha256(raw).hexdigest(),
        ranking=list(scores),
        choice=choice,
        clear=clear,
        scores=scores,
        references=dict(zip(("tree", "released"), targets.tolist(), strict=True)),
        comparisons=pairs,
        omit=choices(omit, names),
        resample=choices(bootstrap, names),
    )


def show(result):
    print("Mixture                       Binary   Multi.     Reg.     Mean      A       B")
    for name in result["ranking"]:
        r = result["scores"][name]
        numbers = (*r["tasks"].values(), r["mean"], *r["seeds"])
        print(f"{LABELS[name]:<28}", " ".join(f"{n:7.4f}" for n in numbers))
    for k, v in result["references"].items():
        print(f"{k.capitalize():<28} {v:.5f}")
    comment = "clear winner" if result["clear"] else "provisional"
    print(f"Carry forward {LABELS[result['choice']]} ({comment})")
    for p in result["comparisons"]:
        lo, hi = p["simultaneous"]
        print(f"{p['higher']} vs {p['lower']}  {p['mean']:+.5f}  [{lo:+.5f}, {hi:+.5f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("errors", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    raw = args.errors.read_bytes()
    if args.sha256 and hashlib.sha256(raw).hexdigest() != args.sha256:
        parser.error("dataset error file does not match the recorded digest")
    result = analyze(raw)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        show(result)
