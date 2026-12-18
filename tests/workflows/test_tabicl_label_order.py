"""Direct pair distances are an independent oracle for multiclass order diagnostics."""

import sys
from importlib import import_module
from itertools import permutations
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("label_order")


def test_random_class_order_has_zero_expected_excess(study: ModuleType) -> None:
    centers = np.asarray([[0, 1], [1, 1], [1, 2], [5, 4]], dtype=float)
    all_pairs = np.array([np.sum((a - b) ** 2) for a, b in permutations(centers, 2)])
    observed: list[float] = []
    for order in permutations(range(len(centers))):
        x = centers[list(order)]
        adjacent = np.square(np.diff(x, axis=0)).sum(1)
        value = study.adjacency(x)
        assert value == pytest.approx(1 - adjacent.mean() / all_pairs.mean())
        observed.append(value)
    assert np.mean(observed) == pytest.approx(0)
    assert study.adjacency(np.ones((4, 1))) is None
    with pytest.raises(ValueError, match="multiclass"):
        study.adjacency(np.ones((2, 1)))


def test_tied_ranks_categorical_frequencies_and_missing_support(study: ModuleType) -> None:
    view = SimpleNamespace(
        task_type="multiclass",
        classes=("a", "c", "b"),
        context_targets=("a", "a", "c", "c", "b", "b"),
        context_count=6,
        features=[
            SimpleNamespace(kind=k)
            for k in ("continuous", "categorical", "continuous", "continuous")
        ],
        values=np.array([[i // 2, (i // 2 + 2) % 3, i, 0] for i in range(7)], dtype=float),
        tags=np.array([[1, 3, 1, 1]] * 7),
    )
    view.tags[0, 2] = 0
    result = study.measure(view, 44)
    assert result["classes"] == 3
    assert result["observed"] == pytest.approx(0.25)
    assert result["frequencies"] is None
    assert result["included"] == 2
    assert result["missing"] == 1
    assert result["constant"] == 1
    view.values[-1] = [float("nan")] * 4
    view.tags[-1, :] = 0
    assert study.measure(view, 44) == result
    view.context_targets = ("a",) * 6
    with pytest.raises(ValueError, match="class coverage"):
        study.measure(view, 44)


def test_resampling_keeps_class_counts_fixed_and_reports_empty_tables(study: ModuleType) -> None:
    records = [
        {"classes": 3, "observed": 0.2, "permuted": 0.1},
        {"classes": 3, "observed": 0.2, "permuted": 0.1},
        {"classes": 4, "observed": -0.1, "permuted": -0.05},
        {"classes": 5, "observed": None, "permuted": None},
    ]
    report = study.aggregate(records, "observed")
    assert report["omitted"] == 1
    assert report["original"] == pytest.approx(0.1)
    assert report["permuted"] == pytest.approx(0.05)
    assert report["interval"] == pytest.approx([0.1, 0.1])
    assert report["flagged"]
    with pytest.raises(ValueError, match="no usable"):
        study.aggregate(records[-1:], "observed")


def test_legacy_class_gaps_are_counted_separately_and_fail_on_new_graphs(study: ModuleType) -> None:
    view = SimpleNamespace(classes=("a", "b", "c", "d"), context_targets=("a", "a", "d"))
    assert study.gap(view, ("a", "c", "c"), legacy=True) == {
        "tables": 1,
        "classes_absent": 2,
        "only_two_present": 1,
        "tables_with_unobserved_targets": 1,
        "unobserved_targets": 2,
    }
    with pytest.raises(ValueError, match="new graph"):
        study.gap(view, ("a", "d"), legacy=False)
    with pytest.raises(ValueError, match="vocabulary"):
        study.gap(view, ("e",), legacy=True)
    view.context_targets = view.classes
    assert study.gap(view, ("c", "d"), legacy=False) is None
