"""Trace replay never counts new tasks or lets a fast later window train early."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.queue_model")


def example(model: Any, costs: tuple[float, float]) -> Any:
    case = replace(model.pool.configuration("contextA"), workers=4, count=2, pages=4)
    group = import_module("graph_supply.variable").Group
    slots = [i for i in range(200) if case.role(i)[0] == "native"][:2]
    groups = [group(192, 16, (s,)) for s in slots]
    service = {
        slot: {0: dict(wall=cost, slot=slot, attempt=0, status="accepted")}
        for slot, cost in zip(slots, costs, strict=True)
    }
    return model.Trace("fake", case, groups, service, [5.0, 5.0], dict(wait_fraction=0, cold_s=0))


def test_a_ready_future_group_cannot_jump_an_unfinished_window(model: Any) -> None:
    first = example(model, (1, 10))
    second = example(model, (2, 2))
    case = model.Work([first, second])
    plan = model.Policy("none", 4)
    result = case.estimate(plan, startup=False)
    assert result["service_s"] == 15
    assert result["modeled_s"] == 25
    assert result["modeled_wait_pct"] == 20
    assert result["modeled_tables_s"] == 4 / 25
    assert result["boundary_wait_s"] == 0
    assert result["scheduled_groups"] == 4
    combined = case.estimate(plan, startup=False, chain=2)
    assert combined["modeled_s"] == 21
    assert combined["service_s"] == 15
    assert combined["modeled_wait_pct"] == pytest.approx(100 / 21)


def test_elapsed_work_scales_independently_and_has_a_finite_queue(model: Any) -> None:
    trial = example(model, (1, 10))
    scenario = model.Work([trial] * 3)
    plan = model.Policy("none", 1)
    result = scenario.estimate(plan, startup=False, workers=1)
    assert result["service_s"] == 33
    assert result["modeled_s"] == 46
    assert result["ideal_sustained_wait_floor_pct"] == pytest.approx(100 * (1 - 30 / 33))
    assert scenario.estimate(plan, factor=0.5, startup=False)["service_s"] == 16.5
    with pytest.raises(ValueError, match="invalid simulated"):
        scenario.estimate(plan, workers=65)
    with pytest.raises(ValueError, match="invalid simulated"):
        scenario.estimate(plan, chain=0)


def test_a_long_future_proposal_does_not_delay_a_ready_handoff(model: Any) -> None:
    small = example(model, (1, 1))
    mixed = example(model, (2, 100))
    estimate = model.Work([small, mixed]).estimate(model.Policy("none", 4), startup=False)
    assert estimate["boundary_wait_s"] == 0
    assert estimate["modeled_s"] == 105


def test_extra_lookahead_prepares_a_tail_earlier_without_changing_work(model: Any) -> None:
    pair = example(model, (1, 10))
    work = model.Work([pair, pair])
    small = work.estimate(model.Policy("p1", 1), startup=False)
    large = work.estimate(model.Policy("p4", 4), startup=False)
    assert large["pages"] == 4
    assert (small["peak_in_flight"], large["peak_in_flight"]) == (1, 4)
    assert large["reference_service_s"] == small["reference_service_s"] == 22
    assert large["modeled_wait_pct"] < small["modeled_wait_pct"]
