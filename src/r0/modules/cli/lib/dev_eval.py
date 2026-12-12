"""Small synthetic dev suite for a local training checkpoint."""

import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from r0.modules.episodes import TaskType
from r0.modules.leaderboard import replay_record, save_record
from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.training import controlled_episode, load_checkpoint, resolve_checkpoint

TASKS: tuple[TaskType, ...] = ("regression", "binary", "multiclass")


def dev_eval(source: Path, out: Path) -> str:
    checkpoint, rejected = resolve_checkpoint(source)
    if rejected:
        raise ValueError(f"select a complete checkpoint explicitly: {rejected}")
    state = load_checkpoint(checkpoint)
    manifest = checkpoint / "manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    code = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    model = TinyLearner(
        LearnerConfig(**state["config"]["model"]), rng=torch.Generator().manual_seed(34)
    )
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    out.mkdir(parents=True, exist_ok=False)
    lines = ["task metric value record_sha256"]
    for task in TASKS:
        started, cpu = time.perf_counter(), time.process_time()
        episode = controlled_episode(34001, 0, task)
        with torch.no_grad():
            prediction = model(episode.predictor_view())
        if task == "regression":
            assert prediction.quantiles is not None
            values = prediction.quantiles[:, prediction.levels.index(0.5)].tolist()
        else:
            values = prediction.values.tolist()
        protocol = dict(
            version=1,
            task=task,
            classes=list(episode.classes),
            split="synthetic-dev",
            metric="rmse" if task == "regression" else "brier",
            query_ids=[row.id for row in episode.queries],
            seed=34001,
        )
        evidence = dict(
            kind="fixture",
            status="completed",
            run_id=state["run_id"],
            attempt_id=f"{state['attempt_id']}-{task}",
            training_attempt=state["attempt_id"],
            config=state["config"],
            code=code,
            environment=json.dumps(state["environment"], sort_keys=True),
            generator=dict(name="controlled", version="1", task=episode.episode_id),
            seeds=dict(training=state["config"]["seed"], task=34001, evaluation=34001),
            protocol=protocol,
            targets=list(episode.query_targets),
            prediction_ids=list(prediction.query_ids),
            predictions=values,
            checkpoint=dict(
                location=str(checkpoint.resolve()), sha256=digest, format="training-v1"
            ),
            exposure=dict(tasks=1, query_targets=4, shapes={"12x1": 1}),
            usage=dict(
                device="cpu",
                timestamp_utc=datetime.now(UTC).isoformat(),
                source="dev-inference-process-clock",
                runtime_seconds=time.perf_counter() - started,
                cpu_seconds=time.process_time() - cpu,
                gpu_seconds=0,
                storage_byte_seconds="UNKNOWN",
                estimate_usd="UNKNOWN",
                reserved_usd="UNKNOWN",
                settled_usd="UNKNOWN",
                charges_usd=dict.fromkeys(
                    ("generation", "rejects", "training", "validation", "storage", "transfer"),
                    "UNKNOWN",
                ),
            ),
        )
        path = out / f"{task}.json"
        pin = save_record(path, evidence, checkpoint)
        for metric, value in replay_record(path, pin, protocol, checkpoint).items():
            lines.append(f"{task} {metric} {value:.8g} {pin}")
    table = "\n".join(lines)
    (out / "scores.txt").write_text(table + "\n")
    return table
