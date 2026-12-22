"""Panel-level checks for the same predictions used in the training monitor."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def scorecard(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.scorecard")


def test_context_baseline_is_zero_skill_even_for_a_constant_classifier(scorecard: Any) -> None:
    labels = ("major", "minor")
    context = ("major",) * 9 + ("minor",)
    truth = ("minor", "major", "major", "major")
    logits = np.log(np.asarray([[0.9, 0.1]] * 4))
    scores = scorecard.diagnostics(context, labels, truth, logits)
    assert scores["skill"] == pytest.approx(0)
    assert scores["constant_choice"]
    assert scores["minority_recall"] == 0
    assert scores["majority_recall"] == 1
    assert scores["imbalanced"]
    assert scores["brier"] == pytest.approx((1.62 + 0.02 * 3) / 4)
    shifted = scorecard.diagnostics(context, labels, truth, logits + 1000)
    assert shifted["brier"] == pytest.approx(scores["brier"])
    none = scorecard.diagnostics(context, labels, ("major",) * 4, logits)
    assert none["minority_recall"] is None


def test_skill_and_r2_use_different_baselines(scorecard: Any) -> None:
    observed = scorecard.diagnostics((3.0, 3.0), (), (1.0, 3.0), np.array([3.0, 3.0]))
    assert observed["skill"] == pytest.approx(0)
    assert observed["constant_choice"]
    perfect = scorecard.diagnostics((3.0, 3.0), (), (1.0, 3.0), np.array([1.0, 3.0]))
    assert perfect["skill"] == 1.0
    assert not perfect["constant_choice"]


def test_macro_skill_weights_datasets_after_splits_and_tasks_after_datasets(scorecard: Any) -> None:
    rows = [
        dict(
            number=i,
            split=k,
            task=t,
            skill=q,
            constant_choice=False,
            minority_recall=None,
            majority_recall=None,
            imbalanced=False,
        )
        for i, (t, q) in enumerate(
            [("binary", 1.0), ("binary", 0.5), ("multiclass", 0.0), ("regression", -1.0)]
        )
        for k in (0, 1)
    ]
    a = scorecard.aggregate(rows)
    assert a["binary_skill"] == 0.75
    assert a["skill"] == pytest.approx(-0.25 / 3)
    assert a["minority_recall"] is None
    with pytest.raises(ValueError, match="split"):
        scorecard.aggregate(rows[:-1])
    with pytest.raises(ValueError, match="split"):
        scorecard.aggregate(rows + rows[:1])
