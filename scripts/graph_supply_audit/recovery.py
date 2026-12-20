"""Resume one or both CPU specialists on a deterministic sequence of synthetic training batches."""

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


def paired(root, *, stage, windows=150, split=75):
    """Interrupt both heads after one input boundary and compare the entire continuation."""
    if not 0 < split < windows:
        raise ValueError("invalid interruption")
    plans = {
        k: dict(
            stage=stage, version="normalized-linear-pair-v2", seed=791391, offset=0, steps=count
        )
        for k, count in ((True, windows * 2), (False, windows))
    }

    def make(name):
        return {
            k: learner.Window(
                stability.make(
                    name, k, steps=p["steps"], profile="cpu", device=torch.device("cpu")
                ),
                initial=0,
                target=3,
            )
            for k, p in plans.items()
        }

    def run(pair, start, stop):
        log = []
        for i in range(start, stop):
            for j in range(4):
                batch, key = episode(4 * i + j)
                if j == 3:
                    labels = batch.values[..., 0] + batch.values[..., 1]
                    # Use only the labeled prefix, as in the actual regression feeder.
                    support = labels[:, :14]
                    labels = (labels - support.mean(1, keepdim=True)) / support.std(
                        1, correction=0, keepdim=True
                    )
                    batch = learner.Tensors(batch.values, labels[:, :14], labels[:, 14:])
                    key = hashlib.sha256(
                        batch.values.numpy().tobytes() + labels.numpy().tobytes()
                    ).hexdigest()
                log.append((key, pair[j != 3].add(batch, last=j >= 2)))
        return log

    initial = make(stage)
    run(initial, 0, split)
    before = ck.save_pair(root, initial, plans)
    expected = run(initial, split, windows)
    restored = make(stage)
    cursor = ck.resume_pair(root, restored, plans)
    if cursor != 8 * split or cursor != before["cursor"]:
        raise ValueError("wrong paired cursor")
    log = run(restored, cursor // 8, windows)
    if log != expected:
        raise ValueError("optimizer trajectory changed")
    for k in plans:
        a, b = initial[k], restored[k]
        if (a.tables, a.step, a.trainer.watch.channels) != (
            b.tables,
            b.step,
            b.trainer.watch.channels,
        ):
            raise ValueError("watch or cursor mismatch")
        for field in ("net", "optimizer"):
            torch.testing.assert_close(
                getattr(a.trainer, field).state_dict(),
                getattr(b.trainer, field).state_dict(),
                rtol=0,
                atol=0,
            )
    entry = ck.save_pair(root, restored, plans)
    fresh = None
    if stage != "C":
        next_model = make({"A": "B", "B": "C"}[stage])
        metrics = {"classification": 0.55, "regression": 0.53}
        # Only a fixture for the passing transition branch. Real measured MFU blocks this.
        fixture = stability.Evidence(
            0.01, 0.31, 70.0, 0.01, True, 1.0, 2.0, True, metrics, metrics, 0.02
        )
        ck.advance_pair(root, next_model, source_digest=entry["sha256"], evidence=fixture)
        for k, t in next_model.items():
            if t.step or t.tables or t.trainer.optimizer.state:
                raise ValueError("stale optimizer")
            torch.testing.assert_close(
                t.trainer.net.state_dict(), restored[k].trainer.net.state_dict(), rtol=0, atol=0
            )
        fresh = True
    return dict(
        stage=stage,
        device="cpu",
        tables=entry["cursor"],
        windows=windows,
        split=split,
        classification_steps=restored[True].step,
        regression_steps=restored[False].step,
        matched_tables=entry["cursor"] - cursor,
        matched_updates=sum(row["stepped"] for _, row in log),
        hash=hashlib.sha256("".join(k for k, _ in log).encode()).hexdigest(),
        matched_weights=True,
        matched_optimizer=True,
        matched_watch=True,
        fresh_next_stage=fresh,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    run = paired if args.paired else demonstrate
    for name in stability.STAGES:
        print(json.dumps(run(args.out / name, stage=name)), flush=True)
