"""Apply the replacement decision to anonymous errors after freezing the completed runs."""

import argparse
import json
from pathlib import Path

import context_results as old
import numpy as np
from view_comparisons import LETTERS, comparison, read, scores, summarize

COLUMNS = ["number", "task", "context", "queries", "minority"]
FIXED = ("new_fixed",)
BOTH = (*FIXED, "new_varied")
CONTRASTS = (
    ("new_fixed", "fixed", 1),
    ("new_fixed", "original", 4),
    ("new_varied", "original", 4),
    ("new_varied", "varied", 4),
    ("new_varied", "new_fixed", 4),
)


def describe(tasks, long, delta):
    details = {}
    for group, mask in (("long", long), ("shorter", ~long)):
        values = delta[mask]
        details[group] = float(summarize(tasks[mask], values).mean())
        details[group + "_wins_both"] = int((values > 0).all(1).sum())
    return dict(
        **details,
        wins_each_seed=(delta > 0).sum(0).tolist(),
        wins_both=int((delta > 0).all(1).sum()),
    )


def decision(tasks, long, values):
    modes = BOTH if "new_varied" in values else FIXED
    for name in (*modes, "fixed", "varied", "original"):
        if (
            name not in values
            or values[name].shape != (48, 2)
            or not np.isfinite(values[name]).all()
        ):
            raise ValueError(f"incomplete predictor pair {name}")
    estimates = {}
    passed = {m: [] for m in modes}
    for left, right, count in CONTRASTS:
        if left not in modes:
            continue
        change = values[left] - values[right]
        stats = comparison(tasks, change, count, np.random.default_rng(36709))
        stats["task_intervals_unadjusted95"] = stats.pop("task_intervals")
        estimates[left + "_minus_" + right] = dict(
            **stats, **describe(tasks, long, change), confidence=1 - 0.05 / count
        )
        passed[left].append(stats["supported"])
    interaction = None
    if modes == BOTH:
        diff = (values["new_varied"] - values["new_fixed"]) - (values["varied"] - values["fixed"])
        by_task = summarize(tasks, diff)
        interaction = dict(
            gain=float(by_task.mean()),
            task=by_task.mean(1).tolist(),
            per_seed=by_task.mean(0).tolist(),
            **describe(tasks, long, diff),
        )
    passing = [m for m in modes if all(passed[m])]
    return dict(
        comparisons=estimates,
        interaction=interaction,
        passing=passing,
        unavailable=[name for name in BOTH if name not in modes],
        preference=passing[-1] if passing else "original",
    )


def model_summaries(tasks, long, values, quality):
    result = {}
    reference = float(summarize(tasks, values["released"]).mean())
    for name, array in values.items():
        by_task = summarize(tasks, array)
        result[name] = dict(
            macro=float(by_task.mean()),
            gap_to_released=reference - float(by_task.mean()),
            task=by_task.mean(1).tolist(),
            seed=by_task.mean(0).tolist(),
            long=float(summarize(tasks[long], array[long]).mean()),
            shorter=float(summarize(tasks[~long], array[~long]).mean()),
            **quality[name],
        )
    return result


def analyze(folder, errors_digest, diagnostics_digest):
    prior = old.ROOT / "context-errors.csv"
    tasks, values = scores(prior, old.ERRORS_SHA, old.MODES)
    earlier = read(prior, old.ERRORS_SHA)
    details = read(old.ROOT / "context-diagnostics.csv", old.DIAG_SHA)
    quality = old.check_diagnostics(earlier, details)
    path = folder / "scale-errors.csv"
    current = read(path, errors_digest)
    if len(current) != 48:
        raise ValueError("incomplete replacement evidence")
    modes = BOTH if "new_varied_a" in current[0] else FIXED
    header = COLUMNS + [name + "_" + s for name in modes for s in LETTERS]
    for base, here in zip(earlier, current, strict=True):
        if (
            list(here) != header
            or any(here[k] is None for k in header)
            or any(here[k] != base[k] for k in COLUMNS)
        ):
            raise ValueError("different panel, context or predictor columns")
    task_new, measured = scores(path, errors_digest, modes)
    if not np.array_equal(tasks, task_new):
        raise ValueError("different tasks")
    labels = read(folder / "scale-diagnostics.csv", diagnostics_digest)
    for name in modes:
        values[name] = measured[name]
    quality.update(old.check_diagnostics(current, labels, modes))
    long = np.asarray([r["context"] == "3072" for r in earlier])
    return dict(
        models=model_summaries(tasks, long, values, quality),
        **decision(tasks, long, values),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--errors", required=True, help="published SHA256 of scale-errors.csv")
    parser.add_argument(
        "--diagnostics", required=True, help="published SHA256 of scale-diagnostics.csv"
    )
    args = parser.parse_args()
    print(
        json.dumps(analyze(args.folder, args.errors, args.diagnostics), allow_nan=False, indent=2)
    )
