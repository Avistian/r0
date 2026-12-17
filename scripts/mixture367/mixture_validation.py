"""Measure the contribution of context labels on the fixed synthetic validation set."""

import math
from collections import defaultdict
from statistics import fmean

import numpy as np
import torch

from r0.modules.episodes import CompactPredictorView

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


def metric(net, view, targets):
    value = float(error(net(view), targets))
    if not math.isfinite(value):
        raise ValueError("nonfinite validation error")
    return value if view.classes else math.sqrt(value)


@torch.inference_mode()
def check_context(net, rows, read):
    """Take a callable predictor and a table reader, independent of model architecture."""
    results = []
    groups = defaultdict(list)
    for row in rows:
        view, targets = read(row)
        aligned = metric(net, view, targets)
        seed = int(row["source_sha256"][:16], 16)
        permuted = fmean(metric(net, shuffled(view, seed + i), targets) for i in range(3))
        record = dict(
            arm=row["arm"],
            identity=row["identity"],
            task=view.task_type,
            aligned=aligned,
            shuffled=permuted,
        )
        results.append(record)
        groups[view.task_type].append(record)
    summary = {
        task: dict(
            count=len(group),
            aligned=fmean(r["aligned"] for r in group),
            shuffled=fmean(r["shuffled"] for r in group),
            aligned_wins=sum(r["aligned"] < r["shuffled"] for r in group),
        )
        for task, group in groups.items()
    }
    return dict(rows=results, summary=summary, permutations=3)
