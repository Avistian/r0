"""Preserve categorical metadata through History's small-table column permutations."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


def test_history_moves_dictionary_and_reproduces_legacy_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    plan = import_module("graph_supply.plan")
    pilot = import_module("mixture367.pilot_response")
    job = plan.Job(28067, "history", 0, 233, 4246280787)
    values = np.arange(233, dtype=np.float32)
    raw = np.column_stack([np.sin(values), values % 2])
    y = raw[:, 0].copy()
    params = dict(address=3 * job.address, family="soft-routing", setting=2)
    before, old_target, old_op = pilot.history(raw, y, params, 174)
    assert old_op == "quantized"
    np.testing.assert_array_equal(before, raw[:, ::-1])
    stats: dict[str, Any] = {}
    z, target = plan.routing.render(job, raw, y, stats)
    np.testing.assert_array_equal(z, before)
    np.testing.assert_array_equal(target, old_target)
    assert stats["operation"] == "permuted"
    assert tuple(stats["column_order"]) == (1, 0)
    codes = plan.routing.levels((0, 2), stats)
    assert codes == (2, 0)
    result = plan.source.prepare(z, target, codes, 0, 174)
    expected = plan.source.prepare(raw[:, ::-1], target, (2, 0), 0, 174)
    np.testing.assert_array_equal(result.values, expected.values)


def test_levels_reject_corrupt_metadata_and_separate_quantization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    move = import_module("graph_supply.routing").levels
    assert move((0, 2, 64), dict(operation="quantized")) == (0, 10, 64)
    assert move((0, 2, 64), dict(operation="masked")) == (0, 2, 64)
    assert move((0, 2, 64), dict(operation="permuted", column_order=[2, 0, 1])) == (64, 0, 2)
    for order in [[0, 0], [1], [2, 0], [-1, 0]]:
        with pytest.raises(ValueError, match="permutation"):
            move((0, 2), dict(operation="permuted", column_order=order))


def test_small_category_cannot_borrow_a_larger_columns_dictionary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    source = import_module("graph_supply.source")
    y = np.arange(24, dtype=np.float32)
    x = np.column_stack([y % 2, y % 10])
    x[-1, 0] = 2
    with pytest.raises(ValueError, match="categorical code"):
        source.prepare(x, y, (2, 10), 0, 16)
    x[-1, 0] = np.nan
    assert np.isfinite(source.prepare(x, y, (2, 10), 0, 16).values).all()
