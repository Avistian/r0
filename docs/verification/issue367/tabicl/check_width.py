"""One CPU training step on the widest History table with activation recomputation."""

import argparse
import time
from pathlib import Path

import torch
from mixture367 import mixture_schedule, tabicl_train
from mixture367.tabicl_recompute import recompute

from r0.modules import model


def check_parity(net, pool, record):
    view, targets = tabicl_train.sample(pool, record, 96, 32)
    baseline = net(view)
    tabicl_train.objective(baseline, targets, "shared").backward()
    gradients = {k: v.grad.clone() for k, v in net.named_parameters() if v.grad is not None}
    net.zero_grad(set_to_none=True)
    with recompute(net):
        alternate = net(view)
        tabicl_train.objective(alternate, targets, "shared").backward()
    torch.testing.assert_close(baseline.raw, alternate.raw, atol=1e-5, rtol=1e-4)
    changed = {k: v.grad for k, v in net.named_parameters() if v.grad is not None}
    torch.testing.assert_close(gradients, changed, atol=1e-5, rtol=1e-4)
    delta = max(float((v - changed[k]).abs().max()) for k, v in gradients.items())
    print("gradient tensors", len(gradients), "max absolute error", delta, flush=True)
    net.zero_grad(set_to_none=True)


def check(root, encoding="rank"):
    spec = dict(
        profile="small",
        task="shared",
        mixture="native,history,nine-wide,equal-weight",
        init="labels",
        seed=36701,
        steps=1536,
        batch=4,
        context=3072,
        queries=1024,
        validation=64,
        schedule_version=2 if encoding == "rank" else 3,
        **({"encoding": encoding} if encoding != "rank" else {}),
    )
    plan = mixture_schedule.manifest(root, spec)
    record = next(r for r in plan["training"] if r["arm"] == "history" and r["active"] == 512)
    print("schedule", mixture_schedule.digest(plan), "table", record["identity"], flush=True)
    net = tabicl_train.build(spec, "cpu")
    check_parity(net, root, record)
    before = model.weight_fingerprint(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
    view, targets = tabicl_train.sample(root, record, 3072, 1024)
    assert view.feature_count == 512
    assert view.row_count == 4096
    start = time.monotonic()
    with recompute(net):
        pred = net(view)
        loss = tabicl_train.objective(pred, targets, "shared")
        assert torch.isfinite(loss)
        print("forward seconds", time.monotonic() - start, "loss", float(loss.detach()), flush=True)
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
    assert norm > 0
    opt.step()
    print("update seconds", time.monotonic() - start, "gradient norm", float(norm), flush=True)
    assert before != model.weight_fingerprint(net)
    assert all(bool(torch.isfinite(p).all()) for p in net.parameters())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument(
        "--encoding",
        choices=tabicl_train.ENCODINGS,
        default="rank",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    check(args.pool, args.encoding)
