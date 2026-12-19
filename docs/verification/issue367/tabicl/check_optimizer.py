"""Measure optimizer drift on paired identical gradients using the isolated TabICL package."""

import argparse
import importlib.metadata
import json
import math
import os
import sys
from pathlib import Path

import torch
from check_backbone import example, translation
from mixture367 import tabicl_optimization, tabicl_specialists
from official_reference import no_network

from r0.modules import model


def change(pairs):
    """Compute cosine and relative Frobenius error without flattening the whole network."""
    lhs = rhs = diff = product = 0.0
    for actual, expected in pairs:
        x = actual.double()
        y = expected.double()
        lhs += float(x.square().sum())
        rhs += float(y.square().sum())
        product += float((x * y).sum())
        diff += float((x - y).square().sum())
    return dict(
        cosine=product / math.sqrt(lhs * rhs),
        relative_error=math.sqrt(diff / rhs),
        norm_ratio=math.sqrt(lhs / rhs),
    )


def compare(profile, task, implementation):
    from tabicl.train._muon import Muon

    cfg = model.TabICLv2Config(profile=profile, task=task, v2_layout=True)
    net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(36701))
    local = tabicl_optimization.FullMuon(
        net, 0.0008, cosine_steps=896, fp32=implementation == "muon-v2-fp32"
    )
    raw = dict(net.named_parameters())
    groups = list(translation(net).values())

    def packed(names, *, grad=False):
        return torch.cat([raw[k].grad if grad else raw[k].detach() for k in names])

    original = [torch.nn.Parameter(packed(keys)) for keys in groups]
    optimizer = Muon(
        param_groups=[dict(params=original, use_muon=True)],
        lr=0.0008,
        momentum=0.9,
        weight_decay=0.01,
        use_cautious_wd=False,
        nesterov=True,
        ns_steps=5,
        matched_adamw_rms=0.2,
    )
    outcomes = []
    for step in (1, 2, 3):
        regression = task == "regression"
        view = example(regression, 7, 36710 + step)
        target = torch.linspace(-1.25, 1.75, len(view.queries))
        labels = tuple(target.tolist()) if regression else tuple(map(str, range(len(target))))
        local.zero_grad(set_to_none=True)
        local.prepare(step)
        tabicl_specialists.v2_loss(net(view), labels).backward()
        tabicl_specialists.clip(net, 10)
        before = [packed(group) for group in groups]
        with torch.no_grad():
            for param, weight, group in zip(original, before, groups, strict=True):
                # Reset only the parameter to keep the two starting points identical.
                # Accumulated optimizer states retain the same gradient history.
                param.copy_(weight)
                param.grad = packed(group, grad=True)
            lr = local.rates(step)["muon"]
            optimizer.param_groups[0]["lr"] = lr
            local.step()
            optimizer.step()

            def pairs(vectors_only, before=before):
                for group, prev, upstream in zip(groups, before, original, strict=True):
                    if not vectors_only or prev.ndim == 1:
                        yield packed(group) - prev, upstream - prev

            outcomes.append(
                dict(step=step, lr=lr, all=change(pairs(False)), vectors=change(pairs(True)))
            )
    return dict(task=task, profile=profile, tensors=len(original), updates=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", choices=("muon-v2", "muon-v2-fp32"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    version = importlib.metadata.version("tabicl")
    if version != "2.2.1":
        raise ValueError("use the pinned release")
    os.environ.update(WANDB_MODE="disabled", HF_HUB_OFFLINE="1")
    torch.set_num_threads(1)
    sys.addaudithook(no_network)
    results = []
    for profile in ("cpu", "paper"):
        for role in ("classification", "regression"):
            report = compare(profile, role, args.optimizer)
            print(profile, role, [e["all"]["cosine"] for e in report["updates"]], flush=True)
            results.append(report)
    with args.out.open("x") as stream:
        json.dump(
            dict(
                tabicl=version,
                torch=str(torch.__version__),
                optimizer=args.optimizer,
                results=results,
            ),
            stream,
            allow_nan=False,
            indent=2,
        )
        print(file=stream)
