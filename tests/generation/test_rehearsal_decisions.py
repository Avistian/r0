"""Hard decisions can hide useful scores on the same held-out queries."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def decisions(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    return import_module("decision_view")


def row(number: int, **change: Any) -> dict[str, Any]:
    item = dict(
        number=number,
        split=0,
        identity="a",
        task="binary",
        imbalanced=True,
        minority_recall=0.0,
        majority_recall=1.0,
        constant_choice=True,
        auc=0.75,
        log_loss=0.46,
        constant_loss=0.5,
        brier=0.37,
        constant_brier=0.38,
    )
    return {**item, **change}


def test_only_majority_choices_count_for_the_score_comparison(decisions: Any) -> None:
    readings = decisions.describe(
        [
            row(1),
            row(2, auc=0.5, log_loss=0.5, brier=0.39),
            row(3, minority_recall=1.0, majority_recall=0.0),
            row(4, constant_choice=False, majority_recall=0.9),
            row(5, imbalanced=False),
            row(6, task="multiclass"),
            row(7, task="regression"),
        ]
    )
    assert readings == dict(
        splits=5,
        imbalanced=4,
        constant=4,
        majority=3,
        rare=2,
        zero_recall=4,
        ranked=2,
        lower_loss=2,
        lower_brier=2,
    )


def test_dont_infer_zero_recall_for_absent_classes(decisions: Any) -> None:
    for bad in (
        row(1, majority_recall=None),
        row(1, minority_recall=None),
        row(1, constant_choice=False),
        row(1, auc=None),
        row(1, auc=float("nan")),
        row(1, constant_choice=True, minority_recall=0.5),
        row(1, constant_loss=0.0),
        row(1, brier=float("inf")),
    ):
        with pytest.raises(ValueError, match="binary"):
            decisions.describe([bad])
    with pytest.raises(ValueError, match="binary"):
        decisions.describe([row(1), row(1)])


def test_reject_changed_context_or_imbalance_even_at_the_same_total(decisions: Any) -> None:
    a = [row(3), row(4, imbalanced=False)]
    assert decisions.support(a) == decisions.support(a[::-1])
    assert decisions.support(a) != decisions.support([row(3, identity="b"), a[1]])
    assert decisions.support(a) != decisions.support([row(3, imbalanced=False), row(4)])
    assert decisions.support(a) != decisions.support([row(3, split=1), a[1]])
