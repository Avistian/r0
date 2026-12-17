"""Compare local training losses and every parameter gradient with TabICL 2.2.1 offline.

Only call the upstream microbatch operation, with fresh locally seeded weights
and synthetic fixtures. No optimizer, scheduler, dataset loader or tracker is created.
"""

import argparse
import importlib.metadata
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from check_backbone import example, translation, upstream
from mixture367 import tabicl_specialists
from official_reference import no_network

from r0.modules import model
from r0.modules.model.lib.preprocessing import pack


def disabled(*args, **kwargs):
    raise AssertionError("this check must never request a scheduler")


def loss_runner(net, regression):
    # The inference-only environment lacks the optional transformers
    # schedulers. Keep that unused import isolated and fail if called.
    with patch.dict(sys.modules, {"tabicl.train._optim": SimpleNamespace(get_scheduler=disabled)}):
        from tabicl.train._run import Trainer
    runner = Trainer.__new__(Trainer)
    runner.model = net
    runner.regression = regression
    runner.ddp = False
    runner._disable_cudnn_sdp = False
    runner.config = SimpleNamespace(device="cpu", num_quantiles=999, ignore_d=True)
    runner.amp_ctx = nullcontext()
    runner.scaler = torch.amp.GradScaler("cpu", enabled=False)
    return runner


def check(count, seed, profile):
    regression = count == 0
    kind = "regression" if regression else "classification"
    config = model.TabICLv2Config(v2_layout=True, task=kind, profile=profile)
    local = model.TabICLv2(config, rng=torch.Generator().manual_seed(seed)).train()
    ref = upstream(config)
    mapping = translation(local)
    ours = dict(local.named_parameters())
    theirs = {n: p for n, p in ref.named_parameters() if p.requires_grad}
    if set(theirs) != set(mapping):
        raise ValueError("unmatched upstream tensor")
    with torch.no_grad():
        for key, names in mapping.items():
            theirs[key].copy_(torch.cat([ours[n] for n in names]))
    view = example(regression, 7, seed)
    if count:
        view = replace(
            view,
            task_type="binary" if count == 2 else "multiclass",
            classes=tuple(map(str, range(count))),
            context_targets=tuple(str(i % count) for i in range(view.context_count)),
        )
    n = len(view.queries)
    ys = torch.linspace(-1.25, 1.75, n) if regression else torch.arange(n) % count
    targets = tuple(ys.tolist()) if regression else tuple(map(str, ys.tolist()))
    pred = local(view)
    loss = tabicl_specialists.v2_loss(pred, targets)
    loss.backward()

    batch = pack(view, local.packing, torch.device("cpu"))
    x = local._values(batch).unsqueeze(0)
    if regression:
        ys = ((ys.double() - batch.location) / batch.scale).float()
    y = torch.cat([batch.targets.flatten(), ys]).reshape(1, -1)
    sizes = [torch.tensor([v]) for v in (x.size(2), x.size(1), view.context_count)]
    result = loss_runner(ref, regression).run_micro_batch((x, y, *sizes), 0, 1)
    expected = result["pinball" if regression else "ce"]
    torch.testing.assert_close(loss.detach(), loss.new_tensor(expected), rtol=1e-5, atol=1e-6)
    max_diff = 0.0
    for key, names in mapping.items():
        local_grad = torch.cat([ours[n].grad for n in names])
        original = theirs[key].grad
        torch.testing.assert_close(local_grad, original, rtol=1e-3, atol=1e-5)
        max_diff = max(max_diff, float((local_grad - original).abs().max()))
    return dict(
        profile=profile,
        task=view.task_type,
        classes=count,
        seed=seed,
        loss=float(loss.detach()),
        upstream_loss=expected,
        tensors=len(mapping),
        max_gradient_difference=max_diff,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    version = importlib.metadata.version("tabicl")
    if version != "2.2.1":
        raise ValueError("expected pinned model")
    torch.set_num_threads(1)
    os.environ.update(WANDB_MODE="disabled", HF_HUB_OFFLINE="1")
    sys.addaudithook(no_network)
    rows = []
    for schema in ("cpu", "paper"):
        for count in (2, 4, 10, 0):
            rows.append(check(count, 36710 + count, schema))
            print(rows[-1], flush=True)
    with args.out.open("x") as stream:
        json.dump(
            dict(tabicl=version, torch=torch.__version__, fresh_weights=True, results=rows),
            stream,
            indent=2,
            allow_nan=False,
        )
