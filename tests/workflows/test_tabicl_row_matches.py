"""Feature-vector repetition is distinct from reusing a row identity."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("row_matches")


def test_same_values_produce_same_count_with_compact_tokens_or_python_rows(
    rows: ModuleType,
) -> None:
    labels = ("a", "b", "a", "a")
    queries = ("b", "a", "b", "b")
    values = (0, 0, None, "A", 0, None, "B", "A")
    ordinary = [SimpleNamespace(values=(v,)) for v in values]
    view = SimpleNamespace(context=ordinary[:4], queries=ordinary[4:], context_targets=labels)
    compact = SimpleNamespace(
        values=np.array([0, 0, 42, 0, 0, 13, 1, 0], np.float32)[:, None],
        tags=np.array([1, 1, 0, 3, 1, 0, 3, 3], np.uint8)[:, None],
        strings=("A", "B"),
        context_targets=labels,
    )
    expected = rows.measure(view, queries)
    assert rows.measure(compact, queries) == expected
    assert expected["distinct"] == 3
    assert expected["matches"] == 3
    assert expected["conflicted"] == 1
    assert expected["unanimous_correct"] == 1
    assert expected["over_half_matched"] == 1
    with pytest.raises(ValueError, match="count"):
        rows.measure(view, queries[:-1])


def test_bucket_has_separate_input_and_query_denominators(rows: ModuleType) -> None:
    def example(x: float) -> SimpleNamespace:
        return SimpleNamespace(values=(x,))

    context = [example(1.0)] * 4
    first = SimpleNamespace(context=context, context_targets=(1.0,) * 4, queries=[example(1.0)])
    second = SimpleNamespace(
        context=[example(i) for i in range(4)],
        context_targets=(1.0,) * 4,
        queries=[example(2.0), example(5.0), example(6.0)],
    )
    report = rows.aggregate([rows.measure(first, (1.0,)), rows.measure(second, (2.0, 2.0, 2.0))])
    assert report["minimum_distinct_share"] == 0.25
    assert report["below_half_distinct"] == 1
    assert report["over_half_matched"] == 1
    assert report["matches"] == 2
    assert report["queries"] == 4
    assert report["distinct"] == 5
    assert report["inputs"] == 8


def test_removing_matches_keeps_the_context_class_frequencies(rows: ModuleType) -> None:
    check = import_module("novel_queries")
    context = ("b", "a", "b", "b")
    truth = ("b", "a", "a")
    classes = ("a", "b")
    mask = np.array([False, True, True])
    predictions = [[0, 1], [1, 0], [0, 1]]
    base = check.constant(context, classes, len(truth))
    np.testing.assert_array_equal(base, np.tile([[0.25, 0.75]], (3, 1)))
    assert check.errors(truth, classes, base, mask) == pytest.approx((2.375 / 3, 1.125))
    assert check.errors(truth, classes, predictions, mask) == pytest.approx((2 / 3, 1.0))
    with pytest.raises(ValueError, match="shape"):
        check.errors(truth, classes, [0.2, 0.3, 0.2], mask)


def test_regression_recomputes_rmse_after_subsetting(rows: ModuleType) -> None:
    check = import_module("novel_queries")
    baseline = check.constant((-2.0, 2.0), (), 2)
    np.testing.assert_array_equal(baseline, np.zeros(2))
    expected = (np.sqrt(12.5), 4.0)
    inputs = (3.0, 4.0)
    assert check.errors(inputs, (), baseline, np.array([False, True])) == pytest.approx(expected)
    all_rows, novel = check.errors(inputs, (), baseline, np.array([False, False]))
    assert all_rows == pytest.approx(expected[0])
    assert novel is None
