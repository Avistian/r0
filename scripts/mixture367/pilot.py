"""Offline #367 schedule verification, CPU replay, and local operator training adapter."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from r0.modules import delivery, model, training

ARMS = ("native", "history", "revised-split", "nine-wide", "equal-weight")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root, pin, *, fixture=False):
    path = root / "published.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("publication digest mismatch")
    packet = json.loads(raw)
    if (
        packet["version"] != "pilot-367-schedule-v1"
        or packet["status"] != "READY"
        or packet["arm"] not in ARMS
        or packet["seed"] not in (36701, 36702)
        or packet["window"] != 32
        or sha(root / "selection.jsonl") != packet["ledger"]
    ):
        raise ValueError("invalid pilot schedule or ledger")
    count, queries = (8, 1) if fixture else (10000, 1024)
    if (packet["tasks"], packet["examples"]) != (count, count * queries):
        raise ValueError("wrong pilot exposure")
    schedule = root / "ready/schedule.json"
    doc = json.loads(schedule.read_bytes())
    if (
        sha(schedule) != packet["schedule"]
        or len(doc["tasks"]) != count
        or doc["recipe"] != packet["recipe"]
        or doc["identity"] != packet["identity"]
    ):
        raise ValueError("changed schedule")
    return packet


def open_source(root, packet, output, batch):
    return delivery.open_prepared_mixture(
        root / "ready",
        schedule_sha256=packet["schedule"],
        recipe_sha256=packet["recipe"],
        storage_bytes=packet["cap"],
        consumption_out=output,
        workers=2,
        prefetch=2,
        batch_datasets=batch,
    )


def checkpoint(trainer):
    path = trainer.checkpoint()
    digest = sha(path / "manifest.json")
    state = training.load_checkpoint(path)
    if (
        state["steps"] != trainer.steps
        or state["source"]["cursor"] != trainer.tasks
        or state["run_id"] != trainer.run_id
    ):
        raise ValueError("checkpoint progress mismatch")
    # Keep decision points out of ordinary two-checkpoint rotation.
    (path / "published.json").write_text(json.dumps({"manifest": digest, "step": trainer.steps}))
    return dict(step=trainer.steps, path=str(path), manifest_sha256=digest)


def settings(seed, *, probe, seconds, memory_gib):
    """Describe the locked experiment. Constructing a config never starts a device."""
    if type(seed) is not int or seed not in (36701, 36702):
        raise ValueError("unapproved training seed")
    return training.TrainingConfig(
        seed=seed,
        max_steps=200 if probe else 2500,
        checkpoint_steps=200 if probe else 625,
        max_wall_seconds=seconds,
        max_memory_gib=memory_gib,
        device="cuda",
        learning_rate=0.001,
        weight_decay=0.01,
        clip_norm=1.0,
        learning_rate_schedule="linear-cooldown",
        tracking="disabled",
        model=model.LearnerConfig.a100(scale="small", max_features=512),
    )


def forward_work(ledger, config, count):
    """Count GEMM and attention FLOPs for each consumed slot using its actual width and head."""
    work = {}
    d = config.cell_width
    w = 4 * d
    m = config.inducing_states
    n, c = 4096, 3072

    def block(q, k, width):
        return 2 * ((6 * q + 2 * k) * width**2 + 2 * q * k * width)

    with ledger.open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["slot"]
            if i is None:
                continue
            if type(i) is not int or i < 0 or i in work:
                raise ValueError("invalid or duplicate slot")
            f = row["active"]
            regression = row["task_type"] == "regression"
            if (
                type(f) is not int
                or not 1 <= f <= 512
                or row["task_type"] not in ("binary", "multiclass", "regression")
            ):
                raise ValueError("invalid width or head")
            channels = 19 if regression else config.max_classes
            work[i] = (
                2 * n * f * (d + 3 * d * d)
                + (2 * c * (d + w) if regression else 0)
                + config.column_blocks * f * (block(m, c, d) + block(n, m, d))
                + config.row_blocks * n * block(f + 4, f + 4, d)
                + config.icl_blocks * block(n, c, w)
                + 2 * (n - c) * (w * 2 * w + 2 * w * channels)
            )
    if not set(range(count)).issubset(work):
        raise ValueError("missing scheduled slot")
    return [work[i] for i in range(count)]


def operator_run(root, pin, out, *, audit_file, audit_sha256, seconds, memory_gib, probe, batch=4):
    """Local adapter for Piotr's separately authorized worker. Never submits a job."""
    packet = validate(root, pin)
    if type(batch) is not int or batch not in ((4, 8) if probe else (4,)):
        raise ValueError("screen requires batch four and probe permits four or eight")
    raw = audit_file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit_sha256:
        raise ValueError("invalid packing audit digest")
    report = json.loads(raw)
    if (
        report["status"] != "PACKED"
        or report["publication"] != pin
        or report["arm"] != packet["arm"]
    ):
        raise ValueError("packing audit does not match pool")
    config = settings(packet["seed"], probe=probe, seconds=seconds, memory_gib=memory_gib)
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise ValueError("pilot requires operator-owned A100")
    flops = forward_work(root / "selection.jsonl", config.model, config.max_steps * batch)
    torch.cuda.reset_peak_memory_stats()
    result = run(root, packet, out, config, batch)
    result["training_tflops"] = 3 * sum(flops) / result["seconds"] / 1e12
    result["mfu"] = result["training_tflops"] / 312
    result["probe"] = probe
    result["publication"] = pin
    result["launch_authorized"] = False
    (out / "measurement.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False, indent=2)
    )
    return result


def run(root, packet, out, config, batch, *, restart=False, fixture=False):
    """Use only the supplied local ready directory. No provider or submission API."""
    out.mkdir()
    source = open_source(root, packet, out / "consumption", batch)
    trainer = training.Trainer(config, out / "training", source=source)
    records = []
    started = time.monotonic()
    try:
        for step in range(1, config.max_steps + 1):
            trainer.budget.check()
            if config.device == "cuda" and hasattr(trainer, "advance"):
                trainer.advance()
            else:
                trainer.step()
            if step % config.checkpoint_steps == 0:
                records.append(checkpoint(trainer))
                if restart and step == config.checkpoint_steps:
                    trainer.finish("INCOMPLETE")
                    source = open_source(root, packet, out / "resumed", batch)
                    trainer = training.Trainer.resume(
                        Path(records[-1]["path"]), out / "training", source=source
                    )
        if trainer.tasks != config.max_steps * batch or trainer.examples != trainer.tasks * (
            1 if fixture else 1024
        ):
            raise ValueError("consumed exposure mismatch")
        if config.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        waited = sum(r["wait_seconds"] for r in source.measurements)
        trainer.finish()
        return dict(
            seed=config.seed,
            batch_datasets=batch,
            tables_per_second=trainer.tasks / elapsed,
            wait_fraction=None if restart else waited / elapsed,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30 if config.device == "cuda" else None,
            status="FIXTURE_ONLY" if fixture else "COMPLETED",
            arm=packet["arm"],
            schedule=packet["schedule"],
            run_id=trainer.run_id,
            steps=trainer.steps,
            tasks=trainer.tasks,
            examples=trainer.examples,
            seconds=elapsed,
            checkpoints=records,
            weights=model.weight_fingerprint(trainer.model),
        )
    finally:
        source.close()


def exercise(root, pin, out, *, restart=False):
    packet = validate(root, pin, fixture=True)
    config = training.TrainingConfig(
        seed=packet["seed"],
        max_steps=4,
        checkpoint_steps=1,
        tracking="disabled",
        learning_rate_schedule="linear-cooldown",
    )
    return run(root, packet, out, config, 2, restart=restart, fixture=True)


def audit(root, pin, out):
    packet = validate(root, pin)
    config = model.LearnerConfig.a100(scale="small", max_features=512)
    source = open_source(root, packet, out, 4)
    try:
        widths = {}
        for _ in range(2500):
            for e in source.next_batch():
                view = e.predictor_view()
                if view.context_count != 3072 or len(view.query_ids) != 1024:
                    raise ValueError("pilot split mismatch")
                packed = model.pack_input(view, config, torch.device("cpu"))
                width = len(view.features)
                if tuple(packed.numeric.shape) != (4096, width):
                    raise ValueError("pilot shape mismatch")
                widths[width] = widths.get(width, 0) + 1
            source.acknowledge()
        if source.state_dict()["cursor"] != 10000:
            raise ValueError("incomplete audit")
        return dict(
            status="PACKED",
            publication=pin,
            arm=packet["arm"],
            widths=widths,
            launch_authorized=False,
        )
    finally:
        source.close()


def controls():
    """Tiny synthetic E0 probe with an independent posterior and shortcut controls."""
    from dataclasses import replace

    from r0.modules.episodes import Episode, Feature, Row
    from r0.modules.oracles import ClassificationSpec, classification

    episode = Episode(
        "pilot-coin",
        "pilot-coin",
        "binary",
        (Feature("x", "continuous"),),
        tuple(Row(f"c{i}", (float(i),)) for i in range(6)),
        ("H",) * 5 + ("T",),
        (Row("a", (-1.0,)), Row("b", (10.0,))),
        ("H", "T"),
        ("H", "T"),
        "declared",
    )
    oracle = classification(
        episode.predictor_view(), ClassificationSpec("beta_bernoulli", ("H", "T"), (1.0, 1.0), "H")
    )
    learner = model.TinyLearner(
        model.LearnerConfig(), rng=torch.Generator().manual_seed(36701)
    ).eval()

    def predict(e):
        with torch.no_grad():
            return learner(e.predictor_view()).values

    original = predict(episode)
    mutated = predict(replace(episode, query_targets=("T", "H")))
    permuted = predict(replace(episode, queries=episode.queries[::-1], query_targets=("T", "H")))
    altered = predict(replace(episode, context_targets=("T",) * 5 + ("H",)))
    probabilities = oracle.probabilities
    brier = (
        sum(
            sum((p - float(i == j)) ** 2 for i, p in enumerate(row))
            for j, row in enumerate(probabilities)
        )
        / 2
    )
    return dict(
        posterior=probabilities[0],
        exact_brier=brier,
        query_mutation_delta=float((original - mutated).abs().max()),
        query_order_delta=float((original - permuted.flip(0)).abs().max()),
        context_mutation_delta=float((original - altered).abs().max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    result = audit(args.pool, args.sha256, args.out / "audit")
    (args.out / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2))
