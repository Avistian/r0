"""An explicit minimum height applies to all roles and preserves feature exposure."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def curriculum(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.curriculum")


def test_change_only_the_bottom_two_percent_component(curriculum: Any) -> None:
    law = import_module("graph_supply.size_law")
    p = law.heights("C1024", 4096)
    q = law.heights("C128", 4096)
    assert q.sum() == pytest.approx(1.0)
    assert p[64:128].sum() == pytest.approx(0.00994, abs=0.00001)
    assert not np.count_nonzero(q[:128])
    assert np.all(q[128:] > 0)
    assert np.array_equal(q[257:], p[257:])
    assert np.array_equal(law.widths("C1024"), law.widths("C128"))
    assert np.max(np.abs(q.cumsum() - p.cumsum())) < 0.01
    for cap in (25000, 60000):
        assert np.array_equal(law.heights("C1024", cap), law.heights("C128", cap))


def test_version_and_role_counts_are_bound_to_actual_width_and_height_law(curriculum: Any) -> None:
    layout = curriculum.Layout((10000, 400, 49_989_600), seed=3670001)
    w = layout.at(0)
    before = w.case()
    after = w.case(recipe="C128")
    # C128 uses the measured two-window allocation. Changing only the
    # producer count must not change any planned slot or shape.
    assert before.workers == 61
    assert replace(before, recipe="C128", workers=53) == after
    assert replace(before, recipe="C128").series() == after.series()
    assert all(before.role(i) == after.role(i) for i in range(after.count))
    groups = after.series()
    assert min(g.rows for g in groups) >= 128
    assert w.identity(groups, recipe="C128") != w.identity(groups)
    assert w.identity(groups, recipe="C128") == w.identity(after.series(), recipe="C128")
    assert layout.at(10000).case(recipe="C128") == layout.at(10000).case()
    with pytest.raises(ValueError, match="recipe"):
        w.case(recipe="unknown")
