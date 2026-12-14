"""Training behavior through the public training and learner boundaries."""

import math
from pathlib import Path

from r0.modules.model import weight_fingerprint
from r0.modules.training import StepRecord, Trainer, TrainingConfig


def test_mixed_update_changes_weights_and_counts_only_query_examples(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(seed=32, max_steps=2, tracking="disabled"), tmp_path)
    before = weight_fingerprint(trainer.model)
    record = trainer.step()
    assert record.step == 1
    assert record.tasks == 3
    assert record.examples == 12
    assert set(record.losses) == {"regression", "binary", "multiclass"}
    assert all(math.isfinite(value) and value > 0 for value in record.losses.values())
    assert math.isfinite(record.gradient_norm)
    assert weight_fingerprint(trainer.model) != before


def test_nonfinite_update_preserves_failing_task_and_previous_checkpoint(tmp_path: Path) -> None:
    import json

    import pytest
    import torch

    trainer = Trainer(TrainingConfig(max_steps=4, tracking="disabled"), tmp_path)
    checkpoint = trainer.checkpoint()
    with torch.no_grad():
        next(trainer.model.parameters()).fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        trainer.step()
    failure = json.loads((trainer.trace_path.parent / "failed-update.json").read_text())
    assert len(failure["episodes"]) == 3
    assert trainer.steps == 0
    resumed = Trainer.resume(checkpoint, tmp_path)
    assert resumed.step().step == 1


def test_deferred_metrics_and_fused_adamw_match_immediate_cpu_steps(tmp_path: Path) -> None:
    import json

    import torch

    config = TrainingConfig(max_steps=3, tracking="disabled", log_every=2)
    deferred = Trainer(config, tmp_path / "deferred")
    immediate = Trainer(config, tmp_path / "immediate")
    assert deferred.optimizer.defaults["fused"] is True
    immediate.optimizer = torch.optim.AdamW(
        immediate.model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=False,
    )
    # Isolate the optimizer from differences introduced by subsequent backward passes.
    reference = Trainer(config, tmp_path / "same-gradients")
    reference.optimizer = torch.optim.AdamW(
        reference.model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=False,
    )
    expected: list[StepRecord] = []
    steps = []
    for i in range(3):
        expected.append(immediate.step())
        deferred.advance()
        for left, right in zip(
            deferred.model.parameters(), reference.model.parameters(), strict=True
        ):
            right.grad = None if left.grad is None else left.grad.detach().clone()
        reference.optimizer.step()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
        for left, right in zip(
            deferred.model.parameters(), reference.model.parameters(), strict=True
        ):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
        lines = deferred.trace_path.read_text().splitlines() if deferred.trace_path.exists() else []
        rows = [json.loads(line) for line in lines]
        steps = [row for row in rows if row["event"] == "step"]
        assert len(steps) == (0, 2, 3)[i]
    for row, record in zip(steps, expected, strict=True):
        assert math.isclose(row["overall_loss"], record.overall_loss, rel_tol=1e-6)
        assert math.isclose(row["gradient_norm"], record.gradient_norm, rel_tol=1e-6)
    for (name, left), right in zip(
        deferred.model.named_parameters(), immediate.model.parameters(), strict=True
    ):
        # A constant key shift cancels in softmax. Its zero gradient picks up
        # CPU-dependent roundoff in independent backward passes. Test its
        # update above on identical gradients and its effect on all heads below.
        if not name.endswith(".k.bias"):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
    views = [e.predictor_view() for e in deferred.source.next_batch()]
    with torch.no_grad():
        actual = deferred.model.forward_batch(views)
        baseline = immediate.model.forward_batch(views)
    for result, target in zip(actual, baseline, strict=True):
        torch.testing.assert_close(result.raw, target.raw, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.values, target.values, atol=1e-5, rtol=1e-5)
    assert all(math.isfinite(row["gradient_norm"]) for row in steps)


def test_stage_a_needs_a_measured_peak_to_disable_recomputation(tmp_path: Path) -> None:
    from dataclasses import replace

    import pytest

    from r0.modules.model import LearnerConfig

    config = TrainingConfig(
        model=LearnerConfig(execution_profile="a100-v1"), stage="A", tracking="disabled"
    )
    for i, peak in enumerate((None, 63.9, 64.0)):
        trainer = Trainer(replace(config, stage_a_peak_gib=peak), tmp_path / str(i))
        assert trainer.model.activation_checkpointing is (peak != 63.9)
    for stage in ("B", "C"):
        assert Trainer(
            replace(config, stage=stage), tmp_path / stage
        ).model.activation_checkpointing
    with pytest.raises(ValueError, match="peak"):
        replace(config, stage_a_peak_gib=float("nan"))
