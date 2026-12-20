"""Preserve the #367 binary shortcut cutoff and check a fit on disjoint rows."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys,
        "path",
        ["scripts", "scripts/mixture366", "docs/verification/issue367/tabicl", *sys.path],
    )
    return import_module("graph_supply_audit.shortcuts")


@pytest.mark.parametrize("kind", ["numeric", "categorical", "missing"])
def test_secondary_rows_can_challenge_but_never_select_a_shortcut(study: Any, kind: str) -> None:
    key = "0123456789abcdef"
    rows = study.quality.slices(1152, 1152, key)
    y = (np.arange(1152) % 2).astype(float)
    x = np.arange(len(y) * 2, dtype=float).reshape(len(y), 2)
    x[:, 1] = np.where(y == 0, 1.0, np.nan if kind == "missing" else 3.0)
    categories = [False, kind == "categorical"]
    record = study.inspect(x, y, 2, categories, key=key, slot=3, support=len(y))
    assert record["simple"]
    assert record["feature"] == 1
    assert record["confirmed"]
    assert record["check"] == 1
    assert record["shuffled"] < 0.8
    original = study.quality.measure(x, y, 2, categories, key=key, slot=3, support=len(y))
    assert record["simple"] == original["simple"]
    y[rows[2]] = 1 - y[rows[2]]
    changed = study.inspect(x, y, 2, categories, key=key, slot=3, support=len(y))
    assert changed["simple"]
    assert not changed["confirmed"]
    assert changed["check"] < 0


def test_single_class_and_tiny_target_cardinality_are_explicit(study: Any) -> None:
    x = np.arange(128, dtype=float)[:, None]
    y = np.zeros(128)
    options = dict(key="22", slot=3, support=128)
    one = study.inspect(x, y, 2, [False], **options)
    assert not one["simple"]
    assert one["check"] is None
    y[0] = 1
    two = study.inspect(x, y, 0, [False], **options)
    assert two["two_level"]
    assert two["full_two_level"]
    y[1] = 2
    assert not study.inspect(x, y, 0, [False], **options)["full_two_level"]
    with pytest.raises(ValueError, match="labeled"):
        study.inspect(x[:-1], y, 0, [False], **options)
