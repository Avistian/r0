"""Recovery checked through public checkpoints, subsequent updates and predictions."""

from pathlib import Path

import torch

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
