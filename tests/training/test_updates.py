"""Training behavior through the public training and learner boundaries."""

import math
from pathlib import Path

from r0.modules.model import weight_fingerprint
from r0.modules.training import Trainer, TrainingConfig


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
