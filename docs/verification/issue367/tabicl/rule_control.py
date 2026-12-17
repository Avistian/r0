"""Diagnostic training on two known binary rules. This run never enters mixture selection."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from check_rules import CHALLENGES, challenge, flip, score
from mixture367.tabicl_train import evaluate, objective, sample
from mixture367.tabicl_transfer import load_run

TRAIN = ("nonlinear", "categorical")


def diagnostic(net):
    results = {}
    for task in CHALLENGES:
        rows = [score(net, task, seed) for seed in range(83000, 83016)]
        results[task] = {key: fmean(r[key] for r in rows) for key in rows[0]}
    return results


def run(parent, pool, out):
    net, schedule, metadata = load_run(parent)
    spec = metadata["spec"]
    assert spec["profile"] == "small"
    assert spec["seed"] == 36701
    assert spec["steps"] == 768
    assert spec["schedule_version"] == 2
    state = torch.load(parent / "checkpoint.pt", weights_only=True, map_location="cpu")
    opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"])
    opt.load_state_dict(state["optimizer"])
    history = []
    for step in range(513):
        if step:
            net.train()
            opt.zero_grad(set_to_none=True)
            for i, task in enumerate(TRAIN):
                view, y = challenge(task, 70000 + 2 * (step - 1) + i, context=128, queries=32)
                reverse = replace(view, context_targets=flip(view.context_targets))
                for v, labels in ((view, y), (reverse, flip(y))):
                    (objective(net(v), labels, "shared") / 4).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        if step % 32 == 0:
            print("update", step, flush=True)
        if step in (0, 128, 512):
            net.eval()
            result = dict(
                step=step,
                rules=diagnostic(net),
                validation=evaluate(
                    net, (sample(pool, row, 96, 32) for row in schedule["validation"])
                ),
            )
            print(json.dumps(result, allow_nan=False), flush=True)
            history.append(result)
    with out.open("x") as stream:
        json.dump(
            dict(parent=metadata["fingerprint"], history=history), stream, indent=2, allow_nan=False
        )
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.run, args.pool, args.out)
