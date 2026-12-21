"""The cross-stage proposal can add predictors without changing height or quotas."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def width(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.width")


def test_first_stage_is_unchanged(width: Any) -> None:
    case = width.plan.case(width.plan.selected("A")[0])
    groups = [width.Group(1024, 64, (1, 2))]
    assert width.expand(case, groups) == groups


@pytest.mark.parametrize(("stage", "n"), [("B", 18211), ("C", 45170)])
def test_draws_keep_a_narrow_component_and_exact_slot_order(width: Any, stage: str, n: int) -> None:
    case = width.plan.case(width.plan.selected(stage)[0])
    groups = [width.Group(n, 10, tuple(range(i, i + 8))) for i in range(0, 800, 8)]
    groups.append(width.Group(n, 512, (800,)))
    changed = width.expand(case, groups)
    assert changed == width.expand(case, groups)
    assert [i for g in changed for i in g.slots] == list(range(801))
    assert {g.rows for g in changed} == {n}
    assert min(g.width for g in changed) == 10
    assert max(g.width for g in changed) == 512
    assert changed[-1].width == 512
    assert any(g.width > 20 for g in changed[:-1])
    for g in changed:
        assert 1 <= len(g.slots) <= case.capacity(n, g.width)
        assert case.schedule(g).batch == len(g.slots)
