"""Execution cost survives checkpoint rollback and cannot silently reset."""

from pathlib import Path

import pytest

from r0.modules.training import Trainer, TrainingConfig


def test_replayed_work_consumes_the_original_step_budget(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(max_steps=2, tracking="disabled"), tmp_path)
    checkpoint = trainer.checkpoint()
    trainer.step()
    resumed = Trainer.resume(checkpoint, tmp_path)
    resumed.step()
    with pytest.raises(ValueError, match="budget"):
        resumed.step()
    assert resumed.steps == 1


def test_resume_refuses_a_missing_execution_ledger(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(max_steps=3, tracking="disabled"), tmp_path / "run")
    checkpoint = trainer.checkpoint()
    with pytest.raises(ValueError, match="persisted execution budget"):
        Trainer.resume(checkpoint, tmp_path / "new-budget")
