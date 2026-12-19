"""Local verification for matched_metrics."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("matched_metrics")


def test_rare_recall_does_not_follow_the_index_of_the_positive_class(study: ModuleType) -> None:
    labels = ["rare", "usual"]
    truth = ["rare", "rare", "usual", "usual"]
    pred = [[0.8, 0.2], [0.4, 0.6], [0.1, 0.9], [0.3, 0.7]]
    for reverse in (False, True):
        values = [row[::-1] for row in pred] if reverse else pred
        record = {"values": values, "classes": labels[::-1] if reverse else labels}
        item = study.describe(
            truth,
            ["usual"] * 9 + ["rare"],
            record,
            dict(task="binary", error=0.25, brier=0.25, accuracy=0.75, log_loss=0.4, ece=0.11),
        )
        assert item["auc"] == pytest.approx(1.0)
        assert item["rare_recall"] == pytest.approx(0.5)
        assert item["other_recall"] == pytest.approx(1.0)
        assert item["balanced_accuracy"] == pytest.approx(0.75)
        assert item["brier"] == pytest.approx(0.25)


def test_regression_error_is_scaled_within_each_dataset(study: ModuleType) -> None:
    for scale in (1, 100):
        item = study.describe(
            [-scale, scale],
            [],
            dict(classes=[], values=[0, 0], bounds=[[-scale, scale], [0, scale]]),
            dict(task="regression", error=scale, coverage90=1.0),
        )
        assert item["r2"] == pytest.approx(0.0)
        assert item["normalized_rmse"] == pytest.approx(1.0)
        assert item["normalized_width90"] == pytest.approx(1.5)


def test_average_scores_within_dataset_before_comparing(study: ModuleType) -> None:
    results = [[{"auc": 0.5}, {"auc": 0.9}], [{"auc": 1.0}, {"auc": 0.3}]]
    assert study.group(results, [1]) == {"datasets": 1, "auc": pytest.approx(0.6)}
    assert study.group(results, [0, 1])["auc"] == pytest.approx(0.675)
    with pytest.raises(ValueError, match="different fields"):
        study.group([results[0], [{"auc": 0.1}, {"acc": 0.7}]], [0, 1])
    with pytest.raises(ValueError, match="unpaired"):
        study.group([results[0], results[1][:-1]], [0, 1])


def test_paired_metric_uncertainty_keeps_the_two_seeds_together(study: ModuleType) -> None:
    reference = [[{"auc": 0.1}, {"auc": 0.9}]]
    scratch = [[{"auc": 0.3}, {"auc": 0.7}], [{"auc": 0.1}, {"auc": 0.9}]]
    result = study.contrast(scratch, reference, [0, 1], ["auc"])["auc"]
    assert result["delta"] == pytest.approx(0.0)
    assert result["interval"] == pytest.approx([-0.1, 0.1])
    assert result["per_seed"] == pytest.approx([0.0, 0.0])
    assert result["wins"] == 1
    with pytest.raises(ValueError, match="paired"):
        study.contrast(scratch, [*reference, *scratch], [0, 1], ["auc"])
