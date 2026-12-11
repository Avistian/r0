"""The learner publishes a durable checkpoint before rolling data is reclaimed."""

import json
from pathlib import Path
from typing import Any

from r0.modules import delivery as d
from r0.modules.model import LearnerConfig
from r0.modules.training import Trainer, TrainingConfig


def test_training_checkpoints_under_disk_pressure_and_resumes(tmp_path: Path) -> None:
    manifest = d.build_manifest(small=True)
    config = TrainingConfig(
        max_steps=8, checkpoint_steps=1000, model=LearnerConfig(max_queries=8), tracking="disabled"
    )
    options: dict[str, Any] = dict(
        source_revision="source",
        learner_identity="model",
        storage_bytes=65536 + 12288,
        metadata_bytes=65536,
        dataset_bytes_upper=12288,
        startup_datasets=1,
    )
    source = d.RollingDeliverySource(manifest, tmp_path / "rolling", **options)
    source.prepare()
    trainer = Trainer(config, tmp_path / "training", source=source)
    try:
        for _ in range(3):
            trainer.step()
        checkpoint = trainer.checkpoint()
    finally:
        trainer.finish()
    source = d.RollingDeliverySource(manifest, tmp_path / "rolling", **options)
    trainer = Trainer.resume(checkpoint, tmp_path / "training", source=source)
    try:
        for _ in range(5):
            trainer.step()
        trainer.checkpoint()
        assert trainer.steps == 8
        actual = {"model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict()}
    finally:
        trainer.finish()
    ledger = json.loads((tmp_path / "rolling" / "rolling.json").read_text())
    assert ledger["durable_cursor"] == 8
    assert not list((tmp_path / "rolling").glob("*.npz"))
    events = [
        json.loads(line)
        for path in (tmp_path / "training" / "attempts").glob("*/trace.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert any(event.get("event") == "checkpoint" for event in events)

    baseline = Trainer(
        config,
        tmp_path / "baseline",
        source=d.DeliverySource(manifest, tmp_path / "baseline-input"),
    )
    try:
        for _ in range(8):
            baseline.step()
        expected = {
            "model": baseline.model.state_dict(),
            "optimizer": baseline.optimizer.state_dict(),
        }
        comparison = d.compare_training_states(expected, actual)
        assert comparison["matches"], comparison
        assert comparison["maximum_difference"] == 0
    finally:
        baseline.finish()
