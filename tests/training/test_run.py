"""A bounded invocation saves a reusable checkpoint and inspectable report."""

import json
from pathlib import Path

import pytest

from r0.modules.training import TrainingConfig, run_training


def test_training_run_saves_final_progress_and_report(tmp_path: Path) -> None:
    report = run_training(TrainingConfig(max_steps=2, tracking="disabled"), tmp_path)
    assert report["status"] == "PASS"
    assert report["steps"] == 2
    assert report["learning_acceptance"] == "NOT_RUN"
    assert Path(report["checkpoint"]).is_dir()
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["tasks"] == 6
    assert (tmp_path / "report.html").is_file()


def test_orderly_stop_saves_completed_progress_before_returning(tmp_path: Path) -> None:
    from r0.modules.training import ExecutionBudget

    config = TrainingConfig(max_steps=4, tracking="disabled")
    first = run_training(config, tmp_path, stop_after=1)
    budget = ExecutionBudget(tmp_path / "budget.json", max_steps=4, max_seconds=300, memory_gib=2)
    budget.request_stop()
    second = run_training(config, tmp_path, resume=Path(first["checkpoint"]), budget=budget)
    assert second["status"] == "INCOMPLETE"
    assert second["steps"] == 1
    assert second["checkpoint"] != first["checkpoint"]
    assert (Path(second["checkpoint"]) / "complete.json").exists()
    assert second["budget"]["updates"] == 1


@pytest.mark.parametrize("steps", [3, 4])
def test_final_save_preserves_the_previous_checkpoint_boundary(tmp_path: Path, steps: int) -> None:
    from r0.modules.training import Trainer

    report = run_training(
        TrainingConfig(max_steps=steps, checkpoint_steps=2, tracking="disabled"), tmp_path
    )
    final = Path(report["checkpoint"])
    (final / "tensors.npz").write_bytes(b"corrupt final snapshot")
    restored = Trainer.resume(tmp_path, tmp_path)
    assert restored.steps == 2
    assert "checkpoint_fallback" in restored.trace_path.read_text()
