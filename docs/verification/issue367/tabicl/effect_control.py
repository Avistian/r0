"""Test whether freshly generated nominal responses teach category lookup at a cost elsewhere."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch
from lookup import measure, task
from mixture367.category_effects import draw
from mixture367.tabicl_train import evaluate, objective, sample
from mixture367.tabicl_transfer import load_run


def run(parent, pool):
    net, schedule, metadata = load_run(parent)
    config = metadata["spec"]
    assert config["steps"] == 768
    assert config["schedule_version"] == 2
    state = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=True)
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"])
    opt.load_state_dict(state["optimizer"])
    history = []
    for step in range(257):
        if step:
            net.train()
            opt.zero_grad(set_to_none=True)
            for i in range(4):
                view, y = draw(4 * (step - 1) + i)
                (objective(net(view), y, "shared") / 4).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        if step % 32 == 0:
            print("step", step, flush=True)
        if step not in (0, 256):
            continue
        net.eval()
        # Separate addresses for the new prior. The uniform noiseless challenge
        # also uses a different mechanism, a different sampler and disjoint seeds.
        familiar = evaluate(net, (draw(i) for i in range(8000, 8128)))
        original = evaluate(net, (sample(pool, row, 96, 32) for row in schedule["validation"]))
        checks = {}
        for width in (1, 12):
            for levels in (4, 16, 64):
                scores = [measure(net, *task(i, levels, width)) for i in range(32, 48)]
                checks[f"{width}x{levels}"] = {k: fmean(s[k] for s in scores) for k in scores[0]}
        record = dict(step=step, familiar=familiar, original=original, lookup=checks)
        print(json.dumps(record), flush=True)
        history.append(record)
    return dict(parent=metadata["fingerprint"], history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.run, args.pool)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
