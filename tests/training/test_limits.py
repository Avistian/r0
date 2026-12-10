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


def test_resume_cannot_spend_an_unrelated_runs_allowance(tmp_path: Path) -> None:
    config = TrainingConfig(max_steps=4, tracking="disabled")
    first = Trainer(config, tmp_path / "first")
    checkpoint = first.checkpoint()
    second = Trainer(config, tmp_path / "second")
    second.step()
    with pytest.raises(ValueError, match="identity"):
        Trainer.resume(checkpoint, tmp_path / "second")


def test_interruption_charges_reserved_work_not_disconnected_downtime(tmp_path: Path) -> None:
    import json
    import time

    from r0.modules.training import ExecutionBudget

    path = tmp_path / "budget.json"
    budget = ExecutionBudget(path, max_steps=10, max_seconds=300, memory_gib=2)
    record = budget.read()
    record.update(seconds=2.0, active_since=time.time() - 3600, reserved_seconds=5.0)
    path.write_text(json.dumps(record))
    recovered = ExecutionBudget(path, max_steps=10, max_seconds=300, memory_gib=2)
    recovered.start()
    recovered.pause()
    assert recovered.read()["seconds"] < 8
    assert recovered.read()["unknown_seconds_charged"] == 5
