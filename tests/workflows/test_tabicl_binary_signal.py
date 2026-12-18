"""A simple binary rule is chosen without reading the data to be scored."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def stump(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("binary_signal")


def test_numeric_boundaries_use_the_support_and_never_split_equal_values(stump: ModuleType) -> None:
    x = np.arange(32, dtype=float)[:, None]
    y = (x[:, 0] > 15).astype(float)
    rule = stump.fit(x, y, [False])
    assert rule.kind == "numeric"
    assert rule.predict(np.array([[15], [16], [15.5], [np.nan]])) == pytest.approx([0, 1, 0, 0.5])
    assert stump.fit(x * 0, y, [False]).kind == "constant"
    # A perfect split with seven examples in a leaf is ineligible.
    assert stump.fit((x >= 7).astype(float), y, [False]).kind == "constant"
    with pytest.raises(ValueError, match="inputs"):
        stump.fit(x[:-1], y, [False])


def test_support_category_groups_can_cross_numeric_order_and_pool_unknowns(
    stump: ModuleType,
) -> None:
    y = np.tile([0.0, 1.0, 0.0, 1.0], 6)
    for codes in ([1, 2, 3, 4], [42, -55, 102, 3]):
        x = np.tile(codes, 6).astype(float)[:, None]
        rule = stump.fit(x, y, [True])
        q = np.array([*codes, 333, np.nan], dtype=float)[:, None]
        assert rule.kind == "categorical"
        assert rule.predict(q) == pytest.approx([0, 1, 0, 1, 0.5, 0.5])
        tied = stump.fit(x, np.repeat([0.0, 1.0], 12), [True])
        assert tied.kind == "constant"
    x = np.repeat([np.nan, 3.0], 12)[:, None]
    rule = stump.fit(x, np.repeat([1.0, 0.0], 12), [True])
    assert rule.kind == "missing"
    assert rule.predict(np.array([[np.nan], [3], [4]])) == pytest.approx([1, 0, 0])


def test_truth_affects_only_reported_loss_for_a_binary_window(stump: ModuleType) -> None:
    x = np.arange(32, dtype=float)
    context = tuple(SimpleNamespace(values=(v,)) for v in x)
    query = tuple(SimpleNamespace(values=(v,)) for v in (-1.0, 30.0))
    view = SimpleNamespace(
        context=context,
        queries=query,
        task_type="binary",
        context_count=32,
        features=(SimpleNamespace(kind="continuous"),),
        classes=("a", "b"),
        context_targets=("a",) * 16 + ("b",) * 16,
    )
    a = stump.evaluate(view, ("a", "b"))
    b = stump.evaluate(view, ("b", "a"))
    assert a["skill"] == pytest.approx(1.0)
    assert b["skill"] == pytest.approx(-0.6)
    assert a["kind"] == b["kind"] == "numeric"
    assert a["perfect"]
    assert not b["perfect"]
    with pytest.raises(ValueError, match="binary"):
        stump.evaluate(view, ("a", "c"))


def test_query_only_category_is_not_given_a_context_code(stump: ModuleType) -> None:
    data = ["red"] * 8 + ["blue"] * 8 + ["red", "green", None, "blue"]
    values = np.asarray([0] * 8 + [1] * 8 + [0, 2, 0, 1], dtype=float)[:, None]
    tags = np.full((len(values), 1), 3, dtype=np.uint8)
    tags[-2] = 0
    view = SimpleNamespace(
        task_type="binary",
        context_count=16,
        classes=("A", "B"),
        context_targets=("A",) * 8 + ("B",) * 8,
        features=(SimpleNamespace(kind="categorical"),),
    )
    compact = SimpleNamespace(**vars(view), values=values, tags=tags)
    row = SimpleNamespace(
        **vars(view),
        context=tuple(SimpleNamespace(values=(v,)) for v in data[:16]),
        queries=tuple(SimpleNamespace(values=(v,)) for v in data[16:]),
    )
    result = stump.evaluate(compact, ("A", "B", "A", "B"))
    assert result == stump.evaluate(row, ("A", "B", "A", "B"))
    assert result["skill"] == pytest.approx(1 / 3)
