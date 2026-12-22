"""Count CPU tensor storage after a real update of each specialist on tiny toy batches."""

import json

import torch
from graph_supply.learner import Tensors
from rehearsal.next_run import schedule


def storage(groups):
    """Count a backing allocation once, even for multiple non-overlapping views."""
    seen = set()
    sizes = {}
    for key, items in groups.items():
        sizes[key] = 0
        for tensor in items:
            if tensor is None:
                continue
            block = tensor.untyped_storage()
            ref = tensor.device, block.data_ptr()
            if ref not in seen:
                sizes[key] += block.nbytes()
                seen.add(ref)
    return sizes


def census(trainers):
    params = [p for t in trainers for p in t.net.parameters()]
    packed = [p for t in trainers for p in t.optimizer.matrices]
    return storage(
        dict(
            weights=params,
            buffers=[p for t in trainers for p in t.net.buffers()],
            copies=packed,
            gradients=[p.grad for p in params],
            packed_gradients=[p.grad for p in packed],
            momentum=[p for t in trainers for s in t.optimizer.state.values() for p in s.values()],
        )
    )


def measure(profile):
    pair = [
        schedule.create("A", head, 2000, device="cpu", profile=profile, rising=True)
        for head in (True, False)
    ]
    trainers = [w.trainer for w in pair]
    width = trainers[0].net.config.dimensions[0]
    params = sum(p.numel() for t in trainers for p in t.net.parameters())
    initial = census(trainers)
    if initial["weights"] != 4 * params or initial["buffers"] or initial["momentum"]:
        raise ValueError("unexpected initial storage")
    rng = torch.Generator().manual_seed(410)
    for window in pair:
        t = window.trainer
        start = next(t.net.parameters()).detach().clone()
        x = torch.randn(2, 64, 12, generator=rng)
        y = (
            torch.arange(64).expand(2, -1) % 2
            if t.classification
            else torch.randn(2, 64, generator=rng)
        )
        batch = Tensors(x, y[:, :48], y[:, 48:])
        event = window.add(batch, last=True, table_goal=2000)
        if (
            not event["stepped"]
            or window.tables != 2
            or window.step != 1
            or torch.equal(next(t.net.parameters()), start)
            or any(p.grad is None or not torch.isfinite(p.grad).all() for p in t.net.parameters())
            or any(set(s) != {"momentum_buffer"} for s in t.optimizer.state.values())
        ):
            raise ValueError("missing FP32 training state")
    full = census(trainers)
    for t in trainers:
        t.optimizer.zero_grad(set_to_none=True)
    clear = census(trainers)
    m = 4 * params
    extra = initial["copies"]
    if (
        full["gradients"] != m
        or full["packed_gradients"] != extra
        or full["momentum"] != m
        or sum(full.values()) != 3 * m + 2 * extra
        or sum(clear.values()) != 2 * m + extra
    ):
        raise ValueError("unexpected training allocations")
    return dict(
        parameters=params,
        parameter_bytes=m,
        extra_bytes=extra,
        with_gradients=sum(full.values()),
        without_gradients=sum(clear.values()),
        cell_width=width,
        one_grid=2 * 60000 * 512 * width * 2,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({tag: measure(tag) for tag in ("medium", "paper")}, indent=2))
