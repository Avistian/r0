"""Paired sensitivity to datasets on the same query splits and defined metrics."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.paired_metrics")


def test_only_defined_queries_count_and_datasets_receive_equal_weight(metrics: Any) -> None:
    a = [
        dict(task="binary", number=k // 2, split=k % 2, identity=str(k), auc=v)
        for k, v in enumerate([0.6, None, 0.9, 0.8])
    ]
    b = [dict(row, auc=v) for row, v in zip(a, [0.8, None, 0.8, 0.7], strict=True)]
    q = metrics.estimate(a, b[::-1], "binary", "auc")
    assert q["datasets"] == 2
    assert q["splits"] == 3
    assert q["delta"] == pytest.approx(0.05)
    assert q["lower"] == pytest.approx(-0.1)
    assert q["upper"] == pytest.approx(0.2)
    assert q["better"] == 1
    assert q["worse"] == 1
    assert q == metrics.estimate(a, b, "binary", "auc")
    for key, value in [("identity", "changed"), ("auc", 0.7), ("auc", float("nan"))]:
        with pytest.raises(ValueError, match="metric"):
            metrics.estimate(a, [b[0], {**b[1], key: value}, *b[2:]], "binary", "auc")


def test_lower_error_counts_as_better_and_duplicate_scores_fail(metrics: Any) -> None:
    a = [dict(task="regression", number=4, split=k, identity=str(k), rmse=4) for k in (0, 1)]
    b = [dict(r, rmse=3) for r in a]
    q = metrics.estimate(a, b, "regression", "rmse")
    assert q["better"] == 1
    assert q["lower"] == q["upper"] == -1
    with pytest.raises(ValueError, match="duplicate"):
        metrics.estimate(a, b * 2, "regression", "rmse")
    with pytest.raises(ValueError, match="splits"):
        metrics.estimate(a, b[:1], "regression", "rmse")


def test_rank_class_mask_is_verified_separately(metrics: Any) -> None:
    rows = [dict(number=1, split=0, identity="matched", task="multiclass", context=4000)]
    rank = [dict(rows[0], values=[0.6, None, 0.8])]
    result = metrics.with_rank(rows, rank)
    assert result[0]["auc"] == pytest.approx(0.7)
    assert "auc" not in rows[0]
    with pytest.raises(ValueError, match="rank"):
        metrics.with_rank(rows, [dict(rank[0], identity="changed")])
    other = metrics.with_rank(rows, [dict(rank[0], values=[0.7, 0.7, None])])
    with pytest.raises(ValueError, match="support"):
        metrics.estimate(result, other, "multiclass", "auc")
