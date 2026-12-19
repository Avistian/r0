"""Measure the same lookup targets after hiding noise and relaxing the category cap."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from context_study import read
from mixture367 import tabicl_panel as panel
from mixture367.mixture_validation import constant_error, metric
from mixture367.tabicl_transfer import load_run
from panel_study import NAMES, checked


def relevant_only(view):
    (j,) = [i for i, f in enumerate(view.features) if f.kind == "categorical"]

    def restrict(rows):
        return tuple(replace(r, values=(r.values[j],)) for r in rows)

    return replace(
        view,
        features=(view.features[j],),
        context=restrict(view.context),
        queries=restrict(view.queries),
    )


@torch.inference_mode()
def measure(run, raw):
    net, _, metadata = load_run(run)
    rows = checked(raw, metadata["fingerprint"])
    original = net.packing
    if original.category_capacity != 32:
        raise ValueError("unexpected category capacity")
    scores = defaultdict(list)
    for row in rows:
        f = row["family"]
        if f not in ("lookup-8", "lookup-320"):
            continue
        view, truth = panel.example(row["task"], f, row["draw"])
        reduced = relevant_only(view)
        oracle = {
            r.values[0]: y for r, y in zip(reduced.context, reduced.context_targets, strict=True)
        }
        if tuple(oracle[r.values[0]] for r in reduced.queries) != truth:
            raise ValueError("lookup is not solvable")
        # Each iteration sets the packing configuration explicitly. Nothing is saved.
        for cap in (32,) if f == "lookup-8" else (32, 256):
            net.packing = replace(original, category_capacity=cap)
            for x in (view, reduced):
                p = net(x)
                loss = metric(p, truth)
                base = constant_error(x, truth, p)
                if base != row["constant"] or (x is view and cap == 32 and loss != row["loss"]):
                    raise ValueError("lookup replay changed")
                key = f"{f}/columns-{len(x.features)}/cap-{cap}"
                scores[key].append(panel.relative_skill(loss, base))
    if len(scores) != 6 or any(len(v) != 24 for v in scores.values()):
        raise ValueError("incomplete controls")
    return {k: fmean(v) for k, v in scores.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    scores = {}
    for name in NAMES:
        path = args.gpu if name == "gpu" else args.runs / name
        scores[name] = measure(path, read(args.runs / f"{name}-panel.json"))
        print(name, scores[name], flush=True)
    with (args.runs / "lookup-controls.json").open("x") as stream:
        print(json.dumps(scores, allow_nan=False, indent=2), file=stream)
