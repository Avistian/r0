"""Additional ranking diagnostics never participate in training decisions."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def roc(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.roc")


def test_binary_uses_score_differences_and_half_credit_for_ties(roc: Any) -> None:
    scores = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    truth = ["low", "low", "high", "high"]
    labels = ["low", "high"]
    result = roc.rank(labels, truth, scores)
    assert result == [0.875]
    assert roc.rank(labels[::-1], truth, scores[:, ::-1]) == result
    assert roc.rank(labels, truth, scores + np.array([4, 7, -9, 0])[:, None]) == result
    assert roc.rank(labels, ["low"] * 4, scores) == [None]


def test_multiclass_scores_do_not_impute_absent_classes(roc: Any) -> None:
    truth = [0, 1, 2]
    values = np.column_stack((np.eye(3), np.zeros(3)))
    assert roc.rank([0, 1, 2, 3], truth, values) == [1, 1, 1, None]
    assert roc.rank([0, 1, 2, 3], truth, values * 0) == [0.5, 0.5, 0.5, None]
    with pytest.raises(ValueError, match="ranking"):
        roc.rank([0, 1, 2, 3], truth, values * np.nan)


def test_auc_averages_classes_then_splits_then_datasets(roc: Any) -> None:
    rows = [
        dict(number=1, values=[1, 0, None]),
        dict(number=1, values=[0.5, 0.5, 0.5]),
        dict(number=2, values=[None, None, None]),
        dict(number=2, values=[1, 1, 1]),
    ]
    assert roc.pool(rows) == dict(
        auc=0.75, datasets=2, splits=3, undefined_splits=1, undefined_classes=4
    )


def test_local_roc_hook_refuses_noncomparable_scopes(tmp_path: Path, roc: Any) -> None:
    with pytest.raises(ValueError, match="common"):
        roc.score(tmp_path, "digest", "fast", tables=tmp_path)
    with pytest.raises(ValueError, match="missing"):
        roc.summary("digest", [])


def test_auc_curve_never_invents_untested_points(tmp_path: Path, roc: Any) -> None:
    point = dict(stage="A", stage_tables=0, tables=0, snapshot_sha256="hash")
    assert roc.collect(tmp_path, [point], complete=False) == []
    with pytest.raises(ValueError, match="missing"):
        roc.collect(tmp_path, [point], complete=True)


def test_correct_sizes_cannot_hide_different_development_queries(roc: Any) -> None:
    fake = [
        dict(number=i, task=spec.task, split=split, context=4096, identity="fake", values=[1.0])
        for i, spec in roc.dev_panel.descriptors("A")
        if spec.task in roc.TASKS
        for split in (0, 1)
    ]
    with pytest.raises(ValueError, match="ranking splits"):
        roc.summary("digest", fake)
