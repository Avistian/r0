"""Probe what a frozen checkpoint can infer from context on known synthetic rules."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from mixture367.context_tasks import CHALLENGES, challenge
from mixture367.mixture_validation import constant_error, metric
from mixture367.tabicl_transfer import load_run


def flip(labels):
    return tuple("b" if label == "a" else "a" for label in labels)


@torch.inference_mode()
def score(net, task, seed):
    view, targets = challenge(task, seed, context=512, queries=128)
    original = net(view)
    reversed_prediction = net(replace(view, context_targets=flip(view.context_targets)))
    assert original.classes == reversed_prediction.classes == ("a", "b")
    assert original.query_ids == reversed_prediction.query_ids == view.query_ids
    y = torch.tensor([int(k == "b") for k in targets])
    correct = original.values.argmax(-1) == y
    correct_reversed = reversed_prediction.values.argmax(-1) == (1 - y)
    return dict(
        constant=constant_error(view, targets, original),
        brier=(metric(original, targets) + metric(reversed_prediction, flip(targets))) / 2,
        both=float((correct & correct_reversed).float().mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    net, _, metadata = load_run(args.run)
    result = {}
    for task in CHALLENGES:
        rows = [score(net, task, seed) for seed in range(61500, 61516)]
        result[task] = {key: fmean(r[key] for r in rows) for key in rows[0]}
        print(task, result[task], flush=True)
    with args.out.open("x") as stream:
        json.dump(
            dict(fingerprint=metadata["fingerprint"], results=result), stream, allow_nan=False
        )


if __name__ == "__main__":
    main()
