"""Offline #367 schedule verification, CPU replay, and local operator training adapter."""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import delivery, model, training

if __package__:
    from .pilot_metrics import check_peak, emit, memory_progress, report_measurement, scheduled_work
else:
    from pilot_metrics import check_peak, emit, memory_progress, report_measurement, scheduled_work


ARMS = ("native", "history", "nine-wide", "equal-weight")
RETAINED_ARMS = (*ARMS, "revised-split")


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
        or packet["arm"] not in RETAINED_ARMS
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


def open_source(root, packet, output, batch, limit=None):
    return delivery.open_prepared_mixture(
        root / "ready",
        schedule_sha256=packet["schedule"],
        recipe_sha256=packet["recipe"],
        storage_bytes=packet["cap"],
        consumption_out=output,
        workers=4,
        task_limit=limit,
        progress=emit,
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


def settings(seed, *, probe, seconds, memory_gib, entity=None, log_every=10, stage_a_peak_gib=None):
    """Construct the pilot configuration offline."""
    if type(seed) is not int or seed not in (36701, 36702):
        raise ValueError("unapproved training seed")
    if entity is not None and (not isinstance(entity, str) or not entity.strip()):
        raise ValueError("invalid W&B entity")
    stage = {}
    if stage_a_peak_gib is not None:
        if "stage_a_peak_gib" not in training.TrainingConfig.__dataclass_fields__:
            raise ValueError("Stage A measurements require the throughput trainer")
        stage = dict(stage="A", stage_a_peak_gib=stage_a_peak_gib)
    return training.TrainingConfig(
        **stage,
        seed=seed,
        compile_fallback="eager" if probe else None,
        max_steps=200 if probe else 2500,
        checkpoint_steps=200 if probe else 625,
        max_wall_seconds=seconds,
        max_memory_gib=memory_gib,
        device="cuda",
        learning_rate=0.001,
        weight_decay=0.01,
        clip_norm=1.0,
        learning_rate_schedule="linear-cooldown",
        tracking="offline" if entity else "disabled",
        entity=entity,
        log_every=log_every,
        model=model.LearnerConfig.a100(scale="small", max_features=512),
    )


def forward_work(ledger, config, count):
    return scheduled_work(ledger, config, count)[0]


def operator_run(
    root,
    pin,
    out,
    *,
    audit_file,
    audit_sha256,
    seconds,
    memory_gib,
    probe,
    batch=4,
    stage_a_peak_gib=None,
    entity=None,
    log_every=10,
    resume_sha256=None,
    stop_after=None,
):
    """Local adapter for Piotr's separately authorized worker. Never submits a job."""
    packet = validate(root, pin)
    if packet["arm"] not in ARMS:
        raise ValueError("arm retired from training")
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
    config = settings(
        packet["seed"],
        probe=probe,
        seconds=seconds,
        memory_gib=memory_gib,
        stage_a_peak_gib=stage_a_peak_gib,
        entity=entity,
        log_every=log_every,
    )
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise ValueError("pilot requires operator-owned A100")
    flops, widths = scheduled_work(root / "selection.jsonl", config.model, config.max_steps * batch)
    torch.cuda.reset_peak_memory_stats()
    result = run(
        root, packet, out, config, batch, resume_sha256=resume_sha256, stop_after=stop_after
    )
    if result["status"] == "INCOMPLETE":
        return result
    result.update(widths)
    result["training_tflops"] = 3 * sum(flops) / result["seconds"] / 1e12
    result["mfu"] = result["training_tflops"] / 312
    result["probe"] = probe
    result["publication"] = pin
    result["audit_sha256"] = audit_sha256
    result["stage_a_peak_gib"] = stage_a_peak_gib
    result["launch_authorized"] = False
    (out / "measurement.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False, indent=2)
    )
    report_measurement(result)
    return result


def run(
    root,
    packet,
    out,
    config,
    batch,
    *,
    restart=False,
    fixture=False,
    resume_sha256=None,
    stop_after=None,
):
    """Continue only a pinned, published boundary with its original execution budget."""
    if packet["arm"] not in ARMS:
        raise ValueError("arm retired from training")
    setup_started = time.monotonic()
    startup = []
    receipt = out / "resume.json"
    identity = dict(publication=sha(root / "published.json"), config=asdict(config), batch=batch)
    elapsed_before = peak_before = wait_before = 0.0
    records = []
    attempts = []
    if resume_sha256 is not None:
        raw = receipt.read_bytes()
        if hashlib.sha256(raw).hexdigest() != resume_sha256:
            raise ValueError("resume digest mismatch")
        saved = json.loads(raw)
        if saved["identity"] != json.loads(json.dumps(identity)) or restart:
            raise ValueError("resume identity mismatch")
        records = saved["checkpoints"]
        attempts = saved["attempts"]
        startup = saved.get("startup", [])
        elapsed_before = saved["seconds"]
        peak_before = saved["peak_gib"]
        wait_before = saved["wait"]
        last = records[-1]
        previous = last["step"]
        budget = json.loads((out / "training/budget.json").read_bytes())
        if (
            previous >= config.max_steps
            or budget["updates"] != previous
            or budget["active_since"] is not None
        ):
            raise ValueError("resume requires a current idle budget at a nonfinal checkpoint")
        for record in records:
            path = Path(record["path"])
            if (
                path.parent.resolve() != (out / "training/checkpoints").resolve()
                or sha(path / "manifest.json") != record["manifest_sha256"]
            ):
                raise ValueError("resume checkpoint mismatch")
    else:
        previous = 0
        out.mkdir()
    if stop_after is not None and (
        type(stop_after) is not int
        or not previous < stop_after < config.max_steps
        or stop_after % config.checkpoint_steps
    ):
        raise ValueError("stop requires an intermediate checkpoint")

    def opening(folder):
        emit(
            f"pilot_open arm={packet['arm']} seed={config.seed} tables={packet['tasks']} "
            f"attempt={len(attempts) + 1}"
        )
        before = time.monotonic()
        opened = open_source(root, packet, folder, batch, config.max_steps * batch)
        return opened, time.monotonic() - before

    source, open_seconds = opening(out / f"consumption-{len(attempts)}")
    try:
        trainer = (
            training.Trainer.resume(Path(records[-1]["path"]), out / "training", source=source)
            if records
            else training.Trainer(config, out / "training", source=source)
        )
    except BaseException:
        source.close()
        raise

    def peak():
        return (
            max(peak_before, torch.cuda.max_memory_allocated() / 2**30)
            if config.device == "cuda"
            else 0.0
        )

    def wait():
        return wait_before + sum(r["wait_seconds"] for r in source.measurements)

    def progress(line):
        try:
            print(line, file=sys.stderr, flush=True)
        except OSError as error:
            trainer.journal.event("tracking_failure", error=type(error).__name__, phase="progress")

    def label(current):
        arm = packet["arm"]
        phase = "fixture" if fixture else "probe" if config.max_steps == 200 else "screen"
        attempts.append(current.attempt_id)
        setup_seconds = started - setup_started
        startup.append(
            dict(attempt=current.attempt_id, open_seconds=open_seconds, setup_seconds=setup_seconds)
        )
        journal = current.journal
        journal.progress_label = f"pilot_progress arm={arm} seed={config.seed} phase={phase} "
        fields = dict(arm=arm, seed=config.seed, phase=phase, batch=batch)
        journal.event("pilot_attempt", **fields)
        journal.summary(dict(**fields, open_seconds=open_seconds, setup_seconds=setup_seconds))
        tracking = (
            "offline"
            if journal.sink is not None
            else "disabled"
            if config.tracking == "disabled"
            else "unavailable"
        )
        progress(
            f"pilot_start arm={arm} seed={config.seed} phase={phase} batch={batch} "
            f"step={current.steps}/{config.max_steps} log_every={config.log_every} "
            f"wandb={tracking} attempt={current.attempt_id[:8]} "
            f"open_seconds={open_seconds:.3f} setup_seconds={setup_seconds:.3f}",
        )

    started = time.monotonic()
    try:
        label(trainer)
        for step in range(previous + 1, config.max_steps + 1):
            trainer.budget.check()
            if step == 1:
                first_start = time.monotonic()
            if config.device == "cuda" and hasattr(trainer, "advance"):
                trainer.advance()
            else:
                trainer.step()
            if step == 1:
                if config.device == "cuda":
                    torch.cuda.synchronize()
                progress(
                    f"stage=training first_update seconds={time.monotonic() - first_start:.6f}"
                )
            if config.device == "cuda":
                if step == 1 or step % config.log_every == 0:
                    memory_progress(step)
                check_peak(config.stage_a_peak_gib, peak())
            if step % config.checkpoint_steps == 0:
                records.append(checkpoint(trainer))
                saved = dict(
                    identity=identity,
                    checkpoints=records,
                    attempts=attempts,
                    startup=startup,
                    seconds=elapsed_before + time.monotonic() - started,
                    wait=wait(),
                    peak_gib=peak(),
                )
                pending = receipt.with_suffix(".pending")
                pending.write_text(json.dumps(saved, sort_keys=True, allow_nan=False))
                pending.replace(receipt)
                digest = sha(receipt)
                progress(
                    f"pilot_checkpoint arm={packet['arm']} seed={config.seed} step={step} "
                    f"manifest={records[-1]['manifest_sha256']} resume_sha256={digest}",
                )
                if step == stop_after:
                    trainer.finish("INCOMPLETE")
                    return dict(
                        status="INCOMPLETE",
                        run_id=trainer.run_id,
                        steps=step,
                        resume_sha256=digest,
                        startup=startup,
                    )
                if restart and step == config.checkpoint_steps:
                    trainer.finish("INCOMPLETE")
                    elapsed_before = saved["seconds"]
                    setup_started = time.monotonic()
                    source, open_seconds = opening(out / "resumed")
                    trainer = training.Trainer.resume(
                        Path(records[-1]["path"]), out / "training", source=source
                    )
                    started = time.monotonic()
                    label(trainer)
        if trainer.tasks != config.max_steps * batch or trainer.examples != trainer.tasks * (
            1 if fixture else 1024
        ):
            raise ValueError("consumed exposure mismatch")
        if config.device == "cuda":
            torch.cuda.synchronize()
        elapsed = elapsed_before + time.monotonic() - started
        waited = wait()
        trainer.journal.summary(
            dict(
                tables_per_second=trainer.tasks / elapsed,
                tasks=trainer.tasks,
                examples=trainer.examples,
            )
        )
        trainer.finish()
        progress(
            f"pilot_finished arm={packet['arm']} seed={config.seed} tables={trainer.tasks} "
            f"tables/s={trainer.tasks / elapsed:.3f}",
        )
        result = dict(
            startup=startup,
            setup_seconds=sum(s["setup_seconds"] for s in startup)
            if len(startup) == len(attempts)
            else None,
            optimizer=type(trainer.optimizer).__name__,
            precision="bf16"
            if config.device == "cuda" and config.model.execution_profile == "a100-v1"
            else "fp32",
            attempts=attempts,
            tracking=config.tracking,
            log_every=config.log_every,
            seed=config.seed,
            batch_datasets=batch,
            tables_per_second=trainer.tasks / elapsed,
            wait_fraction=None if restart else waited / elapsed,
            peak_gib=peak() if config.device == "cuda" else None,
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
    result["trace_sha256"] = [sha(out / "training/attempts" / a / "trace.jsonl") for a in attempts]
    result["consumption_sha256"] = [
        sha(out / ("resumed" if restart and i else f"consumption-{i}") / "events.jsonl")
        for i in range(len(attempts))
    ]
    return result


def exercise(
    root, pin, out, *, restart=False, entity=None, log_every=10, resume_sha256=None, stop_after=None
):
    packet = validate(root, pin, fixture=True)
    config = training.TrainingConfig(
        seed=packet["seed"],
        max_steps=4,
        checkpoint_steps=1,
        tracking="offline" if entity else "disabled",
        entity=entity,
        log_every=log_every,
        learning_rate_schedule="linear-cooldown",
    )
    return run(
        root,
        packet,
        out,
        config,
        2,
        restart=restart,
        fixture=True,
        resume_sha256=resume_sha256,
        stop_after=stop_after,
    )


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
