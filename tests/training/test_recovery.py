"""Recovery checked through public checkpoints, subsequent updates and predictions."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules.model import weight_fingerprint
from r0.modules.training import Trainer, TrainingConfig, controlled_episode


def test_resume_preserves_next_tasks_updates_and_predictions(tmp_path: Path) -> None:
    config = TrainingConfig(seed=7, max_steps=10, tracking="disabled")
    uninterrupted = Trainer(config, tmp_path / "run")
    uninterrupted.step()
    checkpoint = uninterrupted.checkpoint()
    resumed = Trainer.resume(checkpoint, tmp_path / "run")
    for _ in range(3):
        expected, actual = uninterrupted.step(), resumed.step()
        assert expected.task_ids == actual.task_ids
        assert (expected.step, expected.tasks, expected.examples) == (
            actual.step,
            actual.tasks,
            actual.examples,
        )
        assert expected.losses == actual.losses
        assert expected.gradient_norm == actual.gradient_norm
    view = controlled_episode(99, 0, "regression").predictor_view()
    torch.testing.assert_close(
        uninterrupted.model(view).values, resumed.model(view).values, rtol=0, atol=0
    )


def test_latest_resume_reports_corruption_and_uses_previous_complete_checkpoint(
    tmp_path: Path,
) -> None:
    trainer = Trainer(TrainingConfig(max_steps=4, tracking="disabled"), tmp_path)
    prior = trainer.checkpoint()
    trainer.step()
    corrupt = trainer.checkpoint()
    (corrupt / "tensors.npz").write_bytes(b"interrupted")
    restored = Trainer.resume(tmp_path, tmp_path)
    assert restored.steps == 0
    assert prior.exists()
    assert "checkpoint_fallback" in restored.trace_path.read_text()


def test_only_load_model_starts_an_independent_stage_with_saved_weights(tmp_path: Path) -> None:
    config = TrainingConfig(seed=7, max_steps=4, tracking="disabled")
    original = Trainer(config, tmp_path / "a")
    original.step()
    checkpoint = original.checkpoint()
    assert original.optimizer.state
    original.finish()
    next_stage = replace(
        config,
        seed=8,
        model=replace(config.model, max_context=128, max_queries=32),
        learning_rate_schedule="warmup-cosine",
        learning_rate=0.005,
        warmup_updates=2,
    )
    trainer = Trainer.resume(checkpoint, tmp_path / "b", only_load_model=True, config=next_stage)
    assert trainer.run_id != original.run_id
    assert trainer.budget.read()["updates"] == 0
    assert original.budget.read()["updates"] == 1
    assert trainer.steps == trainer.tasks == trainer.examples == 0
    assert not trainer.optimizer.state
    assert weight_fingerprint(trainer.model) == weight_fingerprint(original.model)
    fresh = Trainer(next_stage, tmp_path / "fresh")
    assert torch.equal(trainer.rng.get_state(), fresh.rng.get_state())
    assert trainer.source.state_dict() == fresh.source.state_dict()
    fresh.finish()
    assert trainer.step().learning_rate == pytest.approx(0.0025)
    resumed = Trainer.resume(trainer.checkpoint(), tmp_path / "b")
    assert resumed.steps == 1
    assert resumed.optimizer.state
    assert resumed.step().learning_rate == pytest.approx(0.005)
    resumed.finish()
    trainer.finish()


def test_transition_rejects_changed_model_semantics_and_existing_run(tmp_path: Path) -> None:
    config = TrainingConfig(max_steps=4, tracking="disabled")
    original = Trainer(config, tmp_path / "a")
    checkpoint = original.checkpoint()
    original.finish()
    different_heads = replace(config, model=replace(config.model, cell_heads=1))
    with pytest.raises(ValueError, match="architecture"):
        Trainer.resume(checkpoint, tmp_path / "b", only_load_model=True, config=different_heads)
    assert not (tmp_path / "b" / "run.json").exists()
    with pytest.raises(ValueError, match="identity"):
        Trainer.resume(checkpoint, tmp_path / "a", only_load_model=True, config=config)
    with pytest.raises(ValueError, match="only_load_model"):
        Trainer.resume(checkpoint, tmp_path / "a", config=replace(config, learning_rate=0.01))
