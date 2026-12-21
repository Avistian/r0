"""The right-shift counterfactual is a size forecast, never a training override."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def height(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.height")


@pytest.mark.parametrize(("limit", "target"), [(4096, 2000), (25000, 12500), (60000, 35000)])
def test_projection_shifts_example_ranks_and_keeps_a_short_tail(
    height: Any, limit: int, target: int
) -> None:
    dist = Counter({200 + 2 * i: i + 2 for i in range(90)})
    mapping = height.allocate(dist, limit, target)
    assert sorted(mapping) == sorted(dist)
    assert [mapping[n] for n in sorted(dist)] == sorted(mapping.values())
    assert all(n <= mapping[n] <= limit for n in dist)
    assert sum(dist[n] for n in dist if mapping[n] == n) >= dist.total() / 10
    mean = sum(dist[n] * mapping[n] for n in dist) / dist.total()
    assert abs(mean - target) < 1
    assert height.allocate(Counter(dict(reversed(list(dist.items())))), limit, target) == mapping


def test_rebatch_only_divides_each_original_input_group(height: Any) -> None:
    case = height.plan.case(height.plan.selected("A")[0])
    original = height.Group(512, 512, (10, 4, 3, 5, 2))
    parts = list(height.rebatch(case, original, 4096))
    assert [len(g.slots) for g in parts] == [2, 2, 1]
    assert tuple(i for g in parts for i in g.slots) == original.slots
    for g in parts:
        assert (g.rows, g.width) == (4096, 512)
        assert case.schedule(g).batch == len(g.slots)
    assert original.rows == 512
    with pytest.raises(ValueError, match="height"):
        list(height.rebatch(case, original, 511))


def test_unachievable_height_means_are_rejected(height: Any) -> None:
    with pytest.raises(ValueError, match="unreachable"):
        height.allocate(Counter({128: 5, 4096: 95}), 4096, 2000)
