"""Descriptive task metrics on the same local predictions, outside recipe ranking."""

import math
from statistics import fmean

import numpy as np
from context_study import TASKS
from paper_errors import parts


def describe(truth, context, private, row):
    """Call only after matching the saved predictions and recomputing the original scores."""
    classes = private["classes"]
    prediction = private["values"]
    report = parts(truth, prediction, row["error"], classes)
    if classes:
        report.update({k: row[k] for k in ("accuracy", "log_loss", "brier", "ece")})
        if len(classes) == 2:
            index = min((0, 1), key=lambda k: context.count(classes[k]))
            actual = np.asarray([t == classes[index] for t in truth])
            predicted = np.argmax(prediction, axis=1) == index
            rare = float(predicted[actual].mean())
            other = float((~predicted[~actual]).mean())
            report.update(
                rare_recall=rare,
                other_recall=other,
                balanced_accuracy=(rare + other) / 2,
            )
    else:
        width = np.diff(np.asarray(private["bounds"], dtype=np.float64), axis=1)
        report.update(
            r2=1 - report["normalized_mse"],
            normalized_rmse=math.sqrt(report["normalized_mse"]),
            normalized_width90=float(width.mean() / np.std(truth, dtype=np.float64)),
            coverage90=row["coverage90"],
        )
    if not all(map(math.isfinite, report.values())):
        raise ValueError("nonfinite diagnostic metric")
    return report


def group(items, indices):
    """Give each dataset one vote, regardless of query count or units."""
    if not indices or not items or len(set(map(len, items))) != 1:
        raise ValueError("unpaired diagnostic metrics")
    fields = items[0][indices[0]].keys()
    if any(fields != case[i].keys() for case in items for i in indices):
        raise ValueError("different fields within a task")
    return {
        "datasets": len(indices),
        **{k: fmean(fmean(case[i][k] for case in items) for i in indices) for k in fields},
    }


def contrast(items, baseline, indices, fields):
    """Resample datasets once per group. No tuning or prediction averaging."""
    if len(baseline) not in (1, len(items)) or len({len(v) for v in items + baseline}) != 1:
        raise ValueError("unpaired diagnostic results")
    rng = np.random.default_rng(36709)
    sample = rng.integers(len(indices), size=(10000, len(indices)))
    output = {}
    for key in fields:
        a = np.array([[r[i][key] for i in indices] for r in items])
        b = np.array([[r[i][key] for i in indices] for r in baseline])
        change = a - b
        means = change.mean(axis=0)
        higher = key not in {"brier", "log_loss", "ece", "normalized_rmse"}
        output[key] = dict(
            delta=float(means.mean()),
            interval=np.quantile(means[sample].mean(axis=1), (0.025, 0.975)).tolist(),
            per_seed=change.mean(axis=1).tolist(),
            wins=int(np.count_nonzero(means > 0 if higher else means < 0)),
        )
    return output


def sections_for(rows):
    sections = {t: [i for i, row in enumerate(rows) if row["task"] == t] for t in TASKS}
    sections["imbalanced"] = [i for i, row in enumerate(rows) if row["imbalanced"]]
    return sections


def differences(rows, metrics, names, seeds):
    fields = {
        "binary": ("auc", "balanced_accuracy", "brier", "ece"),
        "multiclass": ("accuracy", "brier", "log_loss"),
        "regression": ("normalized_rmse", "r2"),
        "imbalanced": ("rare_recall", "other_recall", "auc", "brier", "accuracy"),
    }
    groups = sections_for(rows)
    choices = {"released": [metrics["released"]]}
    for mix in names:
        choices[mix] = [metrics[mix, letter] for letter in seeds]
    return {
        k: {
            ref: {
                task: contrast(choices[k], choices[ref], ids, fields[task])
                for task, ids in groups.items()
            }
            for ref in ("released", "10000")
            if k != ref
        }
        for k in names
    }


def summarize(rows, metrics, names, seeds):
    if any(len(entries) != len(rows) for entries in metrics.values()):
        raise ValueError("incomplete diagnostic results")
    choices = {"released": [metrics["released"]]}
    for mix in names:
        choices[mix] = [metrics[mix, letter] for letter in seeds]
    sections = sections_for(rows)
    report = {}
    for key, entries in choices.items():
        values = {s: group(entries, indices) for s, indices in sections.items()}
        # Equal context counts have no minority class. Interpret these two recalls
        # only in the imbalanced subset, where the less frequent class is unique.
        values["binary"].pop("rare_recall")
        values["binary"].pop("other_recall")
        report[key] = values
    return report
