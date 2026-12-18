"""Shape and predictive difficulty use a fixed sample of the synthetic context only."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("walkthrough_inputs")


def test_support_keeps_integer_category_values_and_observed_missingness(audit: ModuleType) -> None:
    v = np.array([[1.0, 4.0], [0, 2], [0, 9], [1, 1.0]])
    tags = np.array([[3, 1], [3, 0], [0, 1], [3, 1]])
    raw = audit.numeric(v, tags, ["17", "4"], [True, False])
    np.testing.assert_equal(raw, [[4.0, 4.0], [17, np.nan], [np.nan, 9.0], [4, 1.0]])
    with pytest.raises(ValueError, match="feature tags"):
        audit.numeric(v, tags, ["17", "4"], [False, True])
    with pytest.raises(ValueError, match="category"):
        audit.numeric(v, tags, ["4"], [True, False])


def test_support_draw_is_disjoint_and_ignores_labels(audit: ModuleType) -> None:
    a = audit.sample_rows("a" * 64)
    assert a.shape == (1024,)
    assert a.min() >= 0
    assert a.max() < 3072
    assert np.unique(a).size == 1024
    np.testing.assert_array_equal(a, audit.sample_rows("a" * 64))
    assert not np.array_equal(a, audit.sample_rows("b" * 64))


def test_shortcut_report_counts_each_task_at_the_right_threshold(audit: ModuleType) -> None:
    rows = [
        dict(task=task, scores={"gbdt": x})
        for task in ("classification", "regression")
        for x in (0.01, 0.02, 0.149, 0.15, 0.98, 0.981)
    ]
    result = audit.difficulty(rows)
    assert result["regression"] == {"tables": 6, "hard": 3, "weak": 1, "above_98": 1, "useful": 4}
    assert result["classification"] == {"tables": 6, "weak": 1, "above_98": 1, "useful": 4}


def test_two_valued_regression_does_not_count_as_classification(audit: ModuleType) -> None:
    data = audit.response(["x", "y"] * 3, ["x", "y", "z"], "multiclass")
    assert data[0] == 3
    assert data[1] == "multiclass"
    data = audit.response(["x", "y"] * 3, ["x", "y", "z"], "binary")
    assert data[0] == 2
    assert data[1] == "binary"
    data = audit.response([2.0, 3.0] * 3, [], "regression")
    assert data[0] == 0
    assert data[1] == "regression"
    with pytest.raises(ValueError, match="class"):
        audit.response(["x", "y"] * 3, ["a", "b"], "binary")
