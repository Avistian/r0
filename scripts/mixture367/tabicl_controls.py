"""Probe whether the frozen network uses context labels to change its predictions."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from r0.modules import model
from r0.modules.episodes import CompactPredictorView, Feature, PredictorView, Row

from .tabicl_train import inventory, sample


def sign_agreement(net, seed, regression):
    # The same query must have opposite answers on two equally valid tables.
    x = torch.randn(128, generator=torch.Generator().manual_seed(seed))
    rows = tuple(Row(str(i), (float(v),)) for i, v in enumerate(x))

    def positive(sign):
        y = tuple(float(v) if regression else ("a" if v < 0 else "b") for v in x[:96] * sign)
        view = PredictorView(
            "regression" if regression else "binary",
            (Feature("x", "continuous"),),
            rows[:96],
            y,
            rows[96:],
            () if regression else ("a", "b"),
            None if regression else "declared",
        )
        return net(view).values[:, -1] > (0 if regression else 0.5)

    return float(((positive(1) == (x[96:] > 0)) & (positive(-1) == (x[96:] < 0))).float().mean())


def flip_count(net, view):
    reversed_view = CompactPredictorView(
        view.task_type,
        view.features,
        view.values,
        view.tags,
        view.strings,
        view.row_ids,
        view.context_count,
        tuple(view.classes[1 - view.classes.index(t)] for t in view.context_targets),
        view.classes,
        view.class_provenance,
    )
    return int((net(view).values.argmax(1) != net(reversed_view).values.argmax(1)).sum())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    net = model.load_tabicl(args.weights)
    if net.config.task != "shared":
        parser.error("this control requires the shared model")
    signs = {
        task: fmean(sign_agreement(net, seed, task == "regression") for seed in range(481, 521))
        for task in ("binary", "regression")
    }
    _, held = inventory(args.pool, 36701)
    counts = {}
    for record in held[1408:1792]:
        if record["task_type"] == "regression":
            continue
        view, _ = sample(args.pool, record, 96, 32)
        if view.task_type == "binary":
            counts[record["identity"]] = flip_count(net, view)
    if not counts:
        raise ValueError("no binary tables for the swap test")
    report = dict(
        weights=model.weight_fingerprint(net),
        sign_agreement=signs,
        changed=sum(counts.values()),
        queries=32 * len(counts),
        per_table=counts,
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    print(signs, report["changed"], report["queries"])


if __name__ == "__main__":
    main()
