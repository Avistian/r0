"""Resume one CPU specialist on a deterministic sequence of synthetic training batches."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from graph_supply import learner, stability
from graph_supply import stage_checkpoint as ck


def episode(index):
    rng = torch.Generator().manual_seed(791391 + index)
    values = torch.randn(2, 20, 7, generator=rng)
    y = (values[:, :, 0] + values[:, :, 1] > 0).long()
    key = hashlib.sha256(values.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    return learner.Tensors(values, y[:, :14], y[:, 14:]), key


def demonstrate(root, *, stage, steps=300, split=150):
    if not 0 < split < steps:
        raise ValueError("invalid interruption")
    plan = dict(stage=stage, version="synthetic-linear-v1", seed=791391, offset=0, steps=steps)

    def create(name):
        return stability.make(name, True, steps=steps, profile="cpu", device=torch.device("cpu"))

    def run(model, start, stop):
        losses = []
        keys = []
        for i in range(start, stop):
            batch, key = episode(i)
            row = model.update(batch, step=i + 1)
            keys.append(key)
            losses.append(row["loss"])
        return losses, keys

    uninterrupted = create(stage)
    run(uninterrupted, 0, split)
    ck.save(root, uninterrupted, uninterrupted.watch, plan, step=split, cursor=split)
    reference, expected = run(uninterrupted, split, steps)
    restored = create(stage)
    step, cursor = ck.resume(root, restored, plan)
    if step != split or cursor != split:
        raise ValueError("cursor mismatch")
    found, keys = run(restored, cursor, steps)
    equal = all(
        torch.equal(p, q)
        for p, q in zip(uninterrupted.net.parameters(), restored.net.parameters(), strict=True)
    )
    gaps = [abs(x - y) / max(abs(y), 1e-8) for x, y in zip(found, reference, strict=True)]
    if (
        not equal
        or keys != expected
        or max(gaps) != 0
        or restored.watch.channels != uninterrupted.watch.channels
    ):
        raise ValueError("interrupted training diverged")
    entry = ck.save(root, restored, restored.watch, plan, step=steps, cursor=steps)
    independent = (
        restored.watch is not uninterrupted.watch
        and restored.optimizer is not uninterrupted.optimizer
    )
    fresh = None
    if stage != "C":
        next_model = create({"A": "B", "B": "C"}[stage])
        # Synthetic fixtures exercise the transition logic. They never qualify a real stage.
        results = {"classification": 0.5, "regression": 0.45}
        fixture = stability.Evidence(
            0.01, 0.35, 60.0, 0.01, True, 1.0, 2.0, True, results, results, 0.02
        )
        ck.advance(root, next_model, source_digest=entry["sha256"], evidence=fixture)
        fresh = not next_model.optimizer.state and all(
            torch.equal(p, q)
            for p, q in zip(restored.net.parameters(), next_model.net.parameters(), strict=True)
        )
        if not fresh:
            raise ValueError("stale optimizer or missing transition weights")
    return dict(
        stage=stage,
        device="cpu",
        steps=steps,
        split=split,
        matched_updates=steps - split,
        matched_tables=2 * (steps - split),
        hash=hashlib.sha256("".join(keys).encode()).hexdigest(),
        matched_weights=equal,
        independent_states=independent,
        max_relative_loss_gap=max(gaps),
        fresh_next_stage=fresh,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for name in stability.STAGES:
        print(json.dumps(demonstrate(args.out / name, stage=name)), flush=True)
