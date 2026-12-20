"""Integrate measured first-block checkpoints into real mixed-shape training."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def curriculum(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.curriculum")


@pytest.mark.parametrize("first", [0, 49057200, 49879600])
@pytest.mark.parametrize(("width", "tables"), [(256, 4), (512, 2)])
def test_measured_groups_include_the_label_storage_and_use_the_only_qualified_batch(
    curriculum: Any,
    first: int,
    width: int,
    tables: int,
) -> None:
    layout = curriculum.Layout((49057200, 822400, 120400), 3670001)
    w = layout.at(first)
    pool = curriculum.variable_pool
    group = curriculum.variable.Group(4096, width, tuple(range(tables)))
    previous = w.case(recipe="C128M6", balanced=True)
    assert previous.capacity(4096, width) == tables - 1
    case = w.case(recipe="C128M6", balanced=True, measured=True)
    assert case.capacity(4096, width) == tables
    assert case.capacity(4095, width) == previous.capacity(4095, width)
    plan = case.schedule(group).balanced()
    assert plan.options()["schedule"].checkpoint_first
    assert 65 <= plan.peak_gib <= 72
    remainder = case.schedule(replace(group, slots=group.slots[:-1])).balanced()
    assert not remainder.options()["schedule"].checkpoint_first
    assert remainder.batch == tables - 1
    with pytest.raises(ValueError, match="capacity"):
        case.schedule(replace(group, slots=(*group.slots, tables)))
    if first == 0:
        case = replace(case, pages=96)
        assert case.page_bytes <= 17 << 20
    with pool.backing(case) as data, pool.Pages(case, data.fileno()) as pages:
        x, s, y = pages.views(case.pages - 1, 4096, width, tables, 2)
        assert x.nbytes + s.nbytes + y.nbytes == tables * 4096 * (4 * width + 8)
        x[-1, -1, -1] = 2
        y[-1, -1] = 7
        del x, s, y
    assert previous.page_bytes <= case.page_bytes
    if first:
        assert isinstance(case, pool.BalancedTall)
        assert case.role(1) == previous.role(1)
        assert case.capacity(case.cap, 512) == previous.capacity(case.cap, 512)


def test_batches_and_policy_identity_survive_series_construction(
    curriculum: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = curriculum.Layout((49057200, 822400, 120400), 3670001)
    w = replace(layout.at(0), count=200)
    case = w.case(recipe="C128M6", measured=True)

    def shapes(recipe: str, rng: Any, size: Any, cap: int) -> Any:
        assert size(4096, 512) == 2
        while True:
            yield 4096, 512, 2

    monkeypatch.setattr(curriculum.variable, "_shapes", shapes)
    groups = case.series()
    assert max(len(g.slots) for g in groups) == 2
    full = sum(len(g.slots) for g in groups if len(g.slots) == 2)
    assert full >= 198
    proof = w.identity(groups, recipe="C128M6", measured=True)
    assert proof != w.identity(groups, recipe="C128M6")
    audit = import_module("graph_supply_audit.curriculum")
    stats = audit.measure(w, recipe="C128M6", measured=True)
    assert stats["shape_sha256"] == proof
    assert stats["first_block_tables"] == full
    assert stats["max_page_bytes"] > 16 << 20
    with pytest.raises(ValueError, match="measured"):
        w.case(recipe="C128M6", measured=1)
