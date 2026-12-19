"""Measure sensitivity to predictor order, category names, and label coding on synthetic data."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from mixture367.mixture_validation import metric
from mixture367.tabicl_train import sample
from mixture367.tabicl_transfer import load_run

from r0.modules.episodes import CompactPredictorView


def changed(view, **columns):
    fields = (
        "task_type",
        "features",
        "values",
        "tags",
        "strings",
        "row_ids",
        "context_count",
        "context_targets",
        "classes",
        "class_provenance",
    )
    return CompactPredictorView(**{**{k: getattr(view, k) for k in fields}, **columns})


def columns(x, rng):
    permutation = rng.permutation(len(x.features))
    return changed(
        x,
        features=tuple(x.features[i] for i in permutation),
        values=x.values[:, permutation],
        tags=x.tags[:, permutation],
    )


def recode(view, y, rng):
    if not view.classes:
        return (
            changed(view, context_targets=tuple(-v for v in view.context_targets)),
            tuple(-v for v in y),
            None,
        )
    size = len(view.classes)
    order = rng.permutation(size)
    # A single random cycle changes all labels, even for binary classification.
    p = np.empty_like(order)
    p[order] = np.roll(order, 1)
    mapping = {k: view.classes[p[i]] for i, k in enumerate(view.classes)}
    return (
        changed(view, context_targets=tuple(mapping[k] for k in view.context_targets)),
        tuple(mapping[k] for k in y),
        p.tolist(),
    )


def change(first, second, *, recoded=False, order=None):
    if first.classes != second.classes or first.query_ids != second.query_ids:
        raise ValueError("prediction order mismatch")
    if first.classes:
        b = second.values[:, order] if recoded else second.values
        tv = 0.5 * (first.values - b).abs().sum(1)
        return float(tv.mean()), float((first.values.argmax(1) != b.argmax(1)).float().mean())
    b = -second.values if recoded else second.values
    return float((first.values - b).abs().mean()) / first.target_scale, None


@torch.inference_mode()
def measure(run, pool):
    net, plan, metadata = load_run(run)
    log = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    return replay(net, plan, metadata, pool, log)


@torch.inference_mode()
def replay(net, plan, metadata, pool, log):
    by_task = defaultdict(lambda: defaultdict(list))
    for j, row in enumerate(plan["validation"]):
        view, truth = sample(pool, row, plan["context"], plan["queries"])
        rng = np.random.default_rng([36710, j])
        first = net(view)
        reordered = net(columns(view, rng))
        coded, y, order = recode(view, truth, rng)
        second = net(coded)
        summary = by_task[view.task_type]
        summary["original"].append(metric(first, truth))
        summary["recoded"].append(metric(second, y))
        summary["columns"].append(metric(reordered, truth))
        for mode, pred in (("columns", reordered), ("recoded", second)):
            magnitude, flipped = change(first, pred, recoded=mode == "recoded", order=order)
            summary[mode + "_change"].append(magnitude)
            if flipped is not None:
                summary[mode + "_flips"].append(flipped)
        if any(f.kind == "categorical" for f in view.features):
            renamed = changed(
                view, strings=tuple(f"token{t}" for t in rng.permutation(len(view.strings)))
            )
            shift, _ = change(first, net(renamed))
            summary["renaming_change"].append(shift)
    counts, results = {}, {}
    for task, fields in by_task.items():
        counts[task] = len(fields["original"])
        results[task] = {k: fmean(v) for k, v in fields.items()}
        # GPU checkpoints are replayed in FP32 on the local CPU.
        tolerance = 1e-4 if "precision" in metadata["spec"] else 1e-6
        if abs(log["metrics"][task]["mean"] - results[task]["original"]) > tolerance:
            raise ValueError("validation replay changed")
    if sum(counts.values()) != 64:
        raise ValueError("incomplete validation panel")
    return dict(counts=counts, results=results, fingerprint=metadata["fingerprint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = measure(args.run, args.pool)
    with args.out.open("x") as stream:
        print(json.dumps(results, allow_nan=False, indent=2), file=stream)
