"""Checkpoint recovery order does not depend on filesystem wall-clock timestamps."""

import hashlib
import json
import os
from pathlib import Path

from r0.modules.training import Trainer, TrainingConfig


def test_rotation_keeps_newest_completed_saves_when_clock_moves_backward(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(max_steps=4, tracking="disabled"), tmp_path)
    oldest = trainer.checkpoint()
    os.utime(oldest, ns=(4_000_000_000_000_000_000, 4_000_000_000_000_000_000))
    trainer.step()
    previous = trainer.checkpoint()
    trainer.step()
    latest = trainer.checkpoint()
    assert previous.is_dir()
    assert latest.is_dir()
    assert not oldest.exists()
    os.utime(previous, ns=(4_000_000_000_000_000_000, 4_000_000_000_000_000_000))
    restored = Trainer.resume(tmp_path, tmp_path)
    assert restored.steps == 2
    (latest / "tensors.npz").write_bytes(b"interrupted")
    fallback = Trainer.resume(tmp_path, tmp_path)
    assert fallback.steps == 1
    assert "checkpoint_fallback" in fallback.trace_path.read_text()


def test_latest_save_after_rollback_can_have_lower_or_equal_step(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(max_steps=4, tracking="disabled"), tmp_path)
    original = trainer.checkpoint()
    (original / "published.json").write_text("{}")
    trainer.step()
    ahead = trainer.checkpoint()
    rolled_back = Trainer.resume(original, tmp_path)
    previous = rolled_back.checkpoint()
    latest = rolled_back.checkpoint()
    os.utime(original, ns=(4_000_000_000_000_000_000, 4_000_000_000_000_000_000))
    os.utime(previous, ns=(4_000_000_000_000_000_000, 4_000_000_000_000_000_000))
    assert original.is_dir()  # Published artifacts survive rotation.
    assert not ahead.exists()
    assert previous.is_dir()
    assert latest.is_dir()
    restored = Trainer.resume(tmp_path, tmp_path)
    assert restored.steps == 0
    assert str(latest) in restored.trace_path.read_text()


def test_legacy_checkpoints_use_progress_when_save_sequence_is_absent(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(max_steps=4, tracking="disabled"), tmp_path)
    prior = trainer.checkpoint()
    trainer.step()
    latest = trainer.checkpoint()
    for checkpoint in (prior, latest):
        # Reconstruct the original on-disk format without sequence metadata.
        state_path = checkpoint / "state.json"
        state = json.loads(state_path.read_text())
        state["mapping"] = [pair for pair in state["mapping"] if pair[0] != "checkpoint_sequence"]
        state_path.write_text(json.dumps(state))
        manifest_path = checkpoint / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["state.json"] = hashlib.sha256(state_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        (checkpoint / "complete.json").write_text(
            json.dumps({"manifest": hashlib.sha256(manifest_path.read_bytes()).hexdigest()})
        )
    os.utime(prior, ns=(4_000_000_000_000_000_000, 4_000_000_000_000_000_000))
    restored = Trainer.resume(tmp_path, tmp_path)
    assert restored.steps == 1
    saved = restored.checkpoint()
    assert saved.is_dir()
    assert latest.is_dir()
    assert not prior.exists()
