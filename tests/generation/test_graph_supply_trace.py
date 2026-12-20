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


def test_measured_warmup_and_real_prefill_are_both_required(model: Any) -> None:
    first = example(model, (1, 10))
    second = example(model, (0.2, 0.2))
    case = model.Work([first, second])
    plan = model.Policy("pre", 4)
    # First two pages cover two tables. A third, rounded down, is one.
    waiting = case.estimate(plan, startup=False, prefill=True)
    assert waiting["first_ready_s"] == 1.0
    assert waiting["fill_tables"] == 1
    assert waiting["fill_s"] == 1.0
    assert waiting["startup_seconds"] == 1.0
    assert waiting["modeled_s"] == 24.0
    assert waiting["modeled_wait_pct"] == pytest.approx(400 / 24)
    slow_device = replace(first, recorded=dict(cold_s=18.0, wait_fraction=0))
    warm = model.Work([slow_device, second]).estimate(plan, prefill=True)
    assert warm["fill_s"] == 1.0
    assert warm["startup_seconds"] == 15.0
    assert warm["modeled_wait_pct"] == 0


def test_preparing_a_prefix_serves_a_real_page_before_a_future_slow_task(
    model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = example(model, (1, 50))
    work = model.Work([trial])

    def latter(task: Any, policy: Any) -> bool:
        return bool(task.gid)

    monkeypatch.setattr(work, "urgent", latter)
    plan = model.Policy("early", 2)
    a = work.estimate(plan, startup=False, prefill=True, workers=1)
    b = work.estimate(replace(plan, prime=1), startup=False, prefill=True, workers=1)
    assert a["fill_s"] == 50
    assert b["fill_s"] == 1
    assert a["service_s"] == b["service_s"] == 51
    assert a["modeled_s"] + a["startup_seconds"] == 60
    assert b["modeled_s"] + b["startup_seconds"] == 56
    with pytest.raises(ValueError, match="invalid simulated"):
        work.estimate(replace(plan, prime=-1))


@pytest.mark.parametrize(("recipe", "first_gid"), [("C128", 1), ("C128M6", 0)])
def test_only_the_observation_trial_prioritizes_its_first_input(
    model: Any, recipe: str, first_gid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    pool = model.pool
    case = replace(pool.cases("linked")[0], count=200, workers=1, pages=2, prefill=1, recipe=recipe)
    ordinary = next(s for s in range(200) if case.role(s)[0] == "native")
    priority = next(s for s in range(200) if case.role(s)[2] == "rare")
    first = pool.variable.Group(128, 2, (ordinary,))
    later = pool.variable.Group(128, 128, (priority,))

    def inventory(instance: Any) -> list[Any]:
        return [first, later]

    monkeypatch.setattr(pool.Extended, "series", inventory)
    process = Mock()
    parent = Mock()
    process.Pipe.return_value = (parent, Mock())
    monkeypatch.setattr(pool.mp, "get_context", Mock(return_value=process))
    farm = pool.Farm(case, -1, Mock())
    with farm:
        assert parent.send.call_args.args[0].gid == first_gid
        assert [r.gid for r in farm.queue] == [1 - first_gid]


def test_released_work_runs_only_after_the_first_page_and_is_still_charged(model: Any) -> None:
    group = import_module("graph_supply.variable").Group
    case = replace(model.pool.cases("linked")[0], workers=2)
    a, b = [i for i in range(200) if case.role(i)[2] == "rare"][:2]
    attempts = {i: dict(status="refused", wall=1) for i in range(16)}
    attempts[16] = dict(status="accepted", wall=20)
    turns = {a: attempts, b: {0: dict(status="accepted", wall=15)}}
    g = group(198, 475, (a, b))
    trace = model.Trace("race", case, [g], turns, [2.0], dict(wait_fraction=0, cold_s=0))
    experiment = model.Work([trace])
    old = model.Policy("standard", 2)
    new = replace(old, release=True)
    before = experiment.estimate(old, startup=False)
    after = experiment.estimate(new, startup=False)
    assert before["modeled_s"] == 53  # 16 + 20 + 15 + training
    assert after["modeled_s"] == 38  # 16 + max(20,15) + training
    assert after["releases"] == 1
    assert after["service_s"] == before["service_s"] == 51
    single = experiment.estimate(new, startup=False, workers=1)
    assert single["modeled_s"] == 53
    assert single["service_s"] == 51


@pytest.mark.parametrize("phase", ["long25", "long60"])
def test_graph_only_replay_has_no_equal_weight_lanes(model: Any, phase: str) -> None:
    case = replace(model.pool.configuration(phase), workers=3, count=1)
    group = import_module("graph_supply.variable").Group
    a = model.pool.configuration("contextA")
    slot = next(i for i in range(1000) if a.role(i)[0] == "equal" and a.role(i)[1] > 2)
    assert case.role(slot)[0] != "equal"
    bundle = group(400, 512, (slot,))
    assert model.speculative.difficult(bundle)
    # This slot needs several ordinary rejection attempts. Stage A speculation
    # would start late addresses at the same time and undercharge the tail.
    proposals = {
        i: dict(
            slot=slot,
            attempt=i,
            wall=1,
            reason=None if i == 7 else "unpredictable",
            status="accepted" if i == 7 else "refused",
        )
        for i in range(8)
    }
    t = model.Trace(phase, case, [bundle], {slot: proposals}, [1.0], dict(cold_s=0))
    result = model.Work([t]).estimate(model.Policy("long", 16), startup=False)
    assert result["service_s"] == 8
    assert result["modeled_s"] == 9
