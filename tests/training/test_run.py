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


def test_stage_transition_commits_new_step_zero_before_updates(tmp_path: Path) -> None:
    config = TrainingConfig(max_steps=2, tracking="disabled")
    original = run_training(config, tmp_path / "a")
    next_stage = TrainingConfig(
        max_steps=3,
        warmup_updates=1,
        learning_rate_schedule="warmup-cosine",
        tracking="disabled",
    )
    out = tmp_path / "b"
    report = run_training(
        next_stage,
        out,
        resume=Path(original["checkpoint"]),
        only_load_model=True,
        stop_after=0,
    )
    assert report["status"] == "PASS"
    assert report["run_id"] != original["run_id"]
    assert Path(report["checkpoint"]).is_relative_to(out)
    assert report["steps"] == 0
    assert report["budget"]["updates"] == 0
    continued = run_training(next_stage, out, resume=Path(report["checkpoint"]))
    assert continued["run_id"] == report["run_id"]
    assert continued["steps"] == 3
    with pytest.raises(ValueError, match="requires"):
        run_training(config, tmp_path / "c", only_load_model=True)
