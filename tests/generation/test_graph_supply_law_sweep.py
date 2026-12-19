"""The measured workload packs groups without changing per-table dimensions or quotas."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def law(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.law_sweep")


def test_actual_dimensions_and_memory_shape_are_reproducible(law: Any) -> None:
    pool = import_module("graph_supply.variable_pool")
    case = law.workload()
    assert case == pool.configuration("packed24")
    assert case.seed == 36741
    assert case.count == 10000
    assert case.calibrated
    assert not case.assigned
    groups = case.series()
    assert groups == case.series()
    assert len({g.rows for g in groups}) >= 40
    assert len({g.width for g in groups}) >= 25
    assert any(g.rows % 16 and g.width % 8 for g in groups)
    typed: Counter[tuple[str, int, str | None]] = Counter()
    for g in groups:
        plan = law.schedule(g)
        assert plan.rows == g.rows
        assert plan.width == g.width
        assert plan.batch == len(g.slots)
        assert plan.peak_gib <= 70
        assert plan.batch * g.rows * (4 * g.width + 8) <= pool.PAGE
        assert len({bool(law.strata.role(s)[1]) for s in g.slots}) == 1
        typed.update(law.strata.role(s) for s in g.slots)
    assert sorted(s for g in groups for s in g.slots) == list(range(10000))
    assert typed == law.strata.quotas(10000)


def test_packed_allocation_ceiling_and_refused_extrapolation(law: Any) -> None:
    cap = law.variable.calibrated_capacity
    pool = import_module("graph_supply.variable_pool")
    for n in (64, 65, 283, 768, 1024, 3037, 4096):
        for f in (1, 7, 128, 256, 447, 512):
            b = cap(n, f)
            assert b * n * (4 * f + 8) <= pool.PAGE
            assert law.step_schedule.resident_gib(n, f, b) <= 70.0
            assert law.step_schedule.resident_gib(n, f, b + 1) > 70.0
    with pytest.raises(ValueError, match="capacity"):
        law.schedule(law.variable.Group(4096, 512, (4, 9)))
    with pytest.raises(ValueError, match="Stage A"):
        cap(4097, 512)


def test_trials_never_claim_a_rate_without_a_complete_variable_inventory(law: Any) -> None:
    case = replace(law.workload(), count=200)
    groups = case.series()
    work = 0

    def trial(plan: Any, head: bool, index: int) -> dict[str, Any]:
        return dict(
            count=plan.batch,
            classification=head,
            loss=0.25,
            grad_norm=2.0,
            seconds=1.0,
            peak_gib=68.0,
            allocated_gib=1.0,
            reserved_gib=69.0,
        )

    events: list[dict[str, Any]] = []
    totals = law.measure(groups, trial, events.append)
    assert totals["tables"] == 200
    assert totals["seconds"] == len(groups)
    assert totals["fits"] == len(groups)
    for r, g in zip(events, groups, strict=True):
        assert r["count"] == len(g.slots)
        work += r["flops"]
    assert totals["flops"] == work
    assert totals["mfu"] == pytest.approx(work / (312e12 * len(groups)))

    def wrong(plan: Any, head: bool, index: int) -> dict[str, Any]:
        return dict(trial(plan, head, index), count=plan.batch + 1)

    with pytest.raises(ValueError, match="group"):
        law.measure(groups, wrong, events.append)
    with pytest.raises(ValueError, match="inventory"):
        law.measure([], trial, events.append)


def test_empty_cuda_capture_keeps_host_separate_and_device_status_explicit(law: Any) -> None:
    audit = import_module("graph_supply_audit.law_sweep")
    reports = [
        dict(
            rows=n,
            width=f,
            batch=1,
            host=[dict(operator="aten::add", ms=1.0, calls=4)],
            device=[],
            backends={
                "aten::_scaled_dot_product_flash_attention": 21,
                "aten::_scaled_dot_product_flash_attention_backward": 21,
            },
        )
        for n, f in ((1024, 64), (4096, 512))
    ]
    clocks, available = audit.profiles(reports)
    assert not available
    assert {r["clock"] for r in clocks} == {"host"}
    with pytest.raises(ValueError, match="profiling"):
        audit.profiles([dict(reports[0], host=[]), reports[1]])
