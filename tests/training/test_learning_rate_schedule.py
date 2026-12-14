"""The proposed cooldown uses stage progress and survives exact restart."""

from pathlib import Path

import pytest

from r0.modules.model import weight_fingerprint
from r0.modules.training import ExecutionBudget, Trainer, TrainingConfig


@pytest.mark.parametrize(
    ("steps", "expected"),
    [(4, [0.001, 0.001, 0.00055, 0.0001]), (5, [0.001, 0.001, 0.0007, 0.0004, 0.0001])],
)
def test_cooldown_records_the_learning_rate_actually_used(
    tmp_path: Path, steps: int, expected: list[float]
) -> None:
    trainer = Trainer(
        TrainingConfig(
            max_steps=steps, learning_rate_schedule="linear-cooldown", tracking="disabled"
        ),
        tmp_path,
    )
    observed: list[float] = []
    for _ in range(steps):
        record = trainer.step()
        assert record.learning_rate == trainer.optimizer.param_groups[0]["lr"]
        observed.append(record.learning_rate)
    trainer.finish()
    assert observed == pytest.approx(expected)


def test_resume_preserves_cooldown_transition_and_final_weights(tmp_path: Path) -> None:
    config = TrainingConfig(
        max_steps=4, learning_rate_schedule="linear-cooldown", tracking="disabled"
    )
    budget = ExecutionBudget(tmp_path / "budget.json", max_steps=6, max_seconds=300, memory_gib=2)
    original = Trainer(config, tmp_path, budget=budget)
    original.step()
    original.step()
    checkpoint = original.checkpoint()
    expected = [original.step(), original.step()]
    weights = weight_fingerprint(original.model)
    original.finish()
    resumed = Trainer.resume(checkpoint, tmp_path, budget=budget)
    actual = [resumed.step(), resumed.step()]
    resumed.finish()
    assert [r.learning_rate for r in actual] == pytest.approx([0.00055, 0.0001])
    assert [r.losses for r in actual] == [r.losses for r in expected]
    assert [r.task_ids for r in actual] == [r.task_ids for r in expected]
    assert weight_fingerprint(resumed.model) == weights
    assert budget.read()["updates"] == 6


def test_stage_warmup_and_cosine_use_the_configured_peak() -> None:
    config = TrainingConfig(
        max_steps=12,
        learning_rate=0.004,
        learning_rate_schedule="warmup-cosine",
        warmup_updates=4,
        final_fraction=0.2,
    )
    assert config.rate_for_update(1) == pytest.approx(0.001)
    assert config.rate_for_update(4) == pytest.approx(0.004)
    assert config.rate_for_update(6) == pytest.approx(0.00353137085)
    assert config.rate_for_update(8) == pytest.approx(0.0024)
    assert config.rate_for_update(12) == pytest.approx(0.0008)


def test_constant_schedule_stays_fixed_and_warmup_needs_room_for_decay() -> None:
    config = TrainingConfig(max_steps=4, learning_rate=0.005)
    assert [config.rate_for_update(i) for i in range(1, 5)] == [0.005] * 4
    for warmup in (True, 0, -1, 4, 5):
        with pytest.raises(ValueError, match="warmup_updates"):
            TrainingConfig(
                max_steps=4, learning_rate_schedule="warmup-cosine", warmup_updates=warmup
            )
    for fraction in (True, -0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="final_fraction"):
            TrainingConfig(
                max_steps=4,
                learning_rate_schedule="warmup-cosine",
                warmup_updates=1,
                final_fraction=fraction,
            )
