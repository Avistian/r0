"""Paired dataset intervals for secondary readings. All results are descriptive."""

import math
from collections import defaultdict
from statistics import fmean

import numpy as np
from graph_supply import review_rules

from . import paired


def with_rank(rows, rank):
    """Reuse validated AUC components, including the undefined one-vs-rest comparisons."""
    lookup = {(r["number"], r["split"]): r for r in rank}
    if len(lookup) != len(rank):
        raise ValueError("duplicate ranking")
    result = []
    for r in rows:
        if r["task"] == "regression":
            result.append(r)
            continue
        a = lookup.pop((r["number"], r["split"]), {})
        if any(a.get(k) != r[k] for k in ("task", "identity", "context")):
            raise ValueError("different ranking split")
        defined = tuple(y is not None for y in a["values"])
        items = [y for y in a["values"] if y is not None]
        result.append(dict(r, auc=fmean(items) if items else None, defined=defined))
    if lookup:
        raise ValueError("unused ranking splits")
    return result


def estimate(left, right, task, metric):
    def group(rows):
        result = {}
        for r in rows:
            if r["task"] != task:
                continue
            key = r["number"], r["split"]
            if key in result:
                raise ValueError("duplicate split")
            result[key] = r
        return result

    a, b = group(left), group(right)
    if a.keys() != b.keys():
        raise ValueError("different development splits")
    grouped = defaultdict(list)
    for k in sorted(a):
        if any(a[k].get(f) != b[k].get(f) for f in ("identity", "defined", "imbalanced")):
            raise ValueError("different metric support")
        x, y = a[k][metric], b[k][metric]
        if x is None and y is None:
            continue
        if x is None or y is None or not all(math.isfinite(z) for z in (x, y)):
            raise ValueError("invalid or unpaired metric")
        grouped[k[0]].append((x, y))
    if not grouped:
        raise ValueError("no defined measurements")
    pairs = np.array([np.mean(v, axis=0) for v in grouped.values()])
    difference = pairs[:, 1] - pairs[:, 0]
    rng = np.random.default_rng(paired.SEED)
    values = rng.choice(difference, (paired.REPEATS, len(pairs)), replace=True).mean(axis=1)
    lo, hi = np.quantile(values, [0.025, 0.975])
    smaller = metric in {"log_loss", "rmse", "brier"}
    oriented = -difference if smaller else difference
    return dict(
        task=task,
        metric=metric,
        direction="lower" if smaller else "higher",
        datasets=len(grouped),
        splits=sum(map(len, grouped.values())),
        first=float(pairs[:, 0].mean()),
        last=float(pairs[:, 1].mean()),
        delta=float(difference.mean()),
        lower=float(lo),
        upper=float(hi),
        better=int(np.sum(oriented > 0)),
        worse=int(np.sum(oriented < 0)),
        tied=int(np.sum(oriented == 0)),
    )


def compare(before, after):
    early, a = before
    late, b = after
    for task in review_rules.TASKS:
        if task == "regression":
            keys = ["rmse", "r2"]
        else:
            keys = ["auc", "log_loss", "brier", "normalized_accuracy"]
            if task == "binary":
                keys.extend(["minority_recall", "majority_recall"])
        for metric in ["skill", *keys]:
            item = estimate(a, b, task, metric)
            key = metric if metric.endswith("_recall") else task + "_" + metric
            for k, point in (("first", early), ("last", late)):
                if not math.isclose(item[k], point[key], abs_tol=1e-7, rel_tol=1e-6):
                    raise ValueError("metric does not reproduce scorecard")
            yield dict(earlier=early["arm"], later=late["arm"], **item)
