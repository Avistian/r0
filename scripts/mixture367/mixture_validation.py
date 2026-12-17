"""Measure the contribution of context labels on the fixed synthetic validation set."""

import math
from collections import defaultdict
from statistics import fmean, median

import numpy as np
import torch

from r0.modules.episodes import CompactPredictorView, PredictorView, Target
from r0.modules.model import Prediction

from .similarity_screen import error


def shuffled(view, seed):
    order = np.random.default_rng(seed).permutation(view.context_count)
    return CompactPredictorView(
        view.task_type,
        view.features,
        view.values,
        view.tags,
        view.strings,
        view.row_ids,
        view.context_count,
        tuple(view.context_targets[i] for i in order),
        view.classes,
        view.class_provenance,
    )


def constant_error(
    view: CompactPredictorView | PredictorView,
    targets: tuple[Target, ...],
    prediction: Prediction | None,
) -> float:
    """What can we predict from the context label distribution alone?"""
    if view.classes:
        frequencies = {k: view.context_targets.count(k) / view.context_count for k in view.classes}
        return fmean(sum((p - (k == y)) ** 2 for k, p in frequencies.items()) for y in targets)
    if prediction is None:
        raise ValueError("regression requires the context location and scale")
    center, scale = prediction.target_location, prediction.target_scale
    return math.sqrt(fmean(((float(y) - center) / scale) ** 2 for y in targets))


def metric(prediction: Prediction, targets: tuple[Target, ...]) -> float:
    value = float(error(prediction, targets))
    if not math.isfinite(value):
        raise ValueError("nonfinite validation error")
    return value if prediction.classes else math.sqrt(value)


def query_spread(prediction):
    """Variation across queries, in total variation or units of context target std."""
    values = prediction.values
    if prediction.classes:
        return float((values - values.mean(0)).abs().sum(1).mean() / 2)
    return float(values.std(correction=0) / prediction.target_scale)


@torch.inference_mode()
def check_context(net, rows, read):
    """Take a callable predictor and a table reader, independent of model architecture."""
    results = []
    groups = defaultdict(list)
    for row in rows:
        view, targets = read(row)
        prediction = net(view)
        aligned = metric(prediction, targets)
        seed = int(row["source_sha256"][:16], 16)
        permuted = fmean(metric(net(shuffled(view, seed + i)), targets) for i in range(3))
        record = dict(
            arm=row["arm"],
            identity=row["identity"],
            task=view.task_type,
            aligned=aligned,
            spread=query_spread(prediction),
            constant=constant_error(view, targets, prediction),
            shuffled=permuted,
        )
        results.append(record)
        groups[view.task_type].append(record)
    summary = {
        task: dict(
            count=len(group),
            median_spread=median(r["spread"] for r in group),
            constant=fmean(r["constant"] for r in group),
            aligned=fmean(r["aligned"] for r in group),
            shuffled=fmean(r["shuffled"] for r in group),
            aligned_wins=sum(r["aligned"] < r["shuffled"] for r in group),
        )
        for task, group in groups.items()
    }
    return dict(rows=results, summary=summary, permutations=3)


def relative_skill(loss: float, baseline: float) -> float:
    """Symmetric, bounded and invariant to the common units of the two losses."""
    if any(v < 0 or not math.isfinite(v) for v in (loss, baseline)):
        raise ValueError("expected finite nonnegative losses")
    scale = max(loss, baseline)
    if not scale:
        return 0.0
    a, b = loss / scale, baseline / scale
    return (b - a) / (a + b)


@torch.inference_mode()
def evaluate(net, data):
    groups = {}
    net.eval()
    for view, targets in data:
        prediction = net(view)
        metric = float(error(prediction, targets))
        if not prediction.classes:
            metric = math.sqrt(metric)
        if not math.isfinite(metric):
            raise ValueError("nonfinite evaluation")
        groups.setdefault(view.task_type, []).append(metric)
    return {k: dict(count=len(values), mean=fmean(values)) for k, values in groups.items()}


@torch.inference_mode()
def balanced_scores(net, rows, read):
    """Report each of the 12 cells separately from the original validation loss."""
    net.eval()
    cells = defaultdict(list)
    for row in rows:
        view, targets = read(row)
        if view.task_type != row["effective_task"]:
            raise ValueError("unexpected task in balanced validation")
        pred = net(view)
        if pred.query_ids != view.query_ids or pred.classes != view.classes:
            raise ValueError("unexpected prediction order in balanced validation")
        score = relative_skill(metric(pred, targets), constant_error(view, targets, pred))
        cells[row["arm"], view.task_type].append(score)
    arms = sorted({arm for arm, _ in cells})
    tasks = ("binary", "multiclass", "regression")
    if len(arms) != 4 or len(cells) != 12 or any(len(v) != 8 for v in cells.values()):
        raise ValueError("incomplete balanced validation")
    values = {a: {t: fmean(cells[a, t]) for t in tasks} for a in arms}
    by_task = {t: fmean(values[a][t] for a in arms) for t in tasks}
    return dict(
        tables=len(rows),
        task=by_task,
        source={a: fmean(v.values()) for a, v in values.items()},
        macro=fmean(by_task.values()),
        cells=values,
    )
