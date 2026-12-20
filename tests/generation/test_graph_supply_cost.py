"""Projection prices the complete live path and separates test credit from training."""

import math
import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def cost(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.training_cost")


def _trial(
    stage: str = "A", phase: str = "speed", rate: float = 100, per_table: float = 0.36
) -> dict[str, Any]:
    count = 10000 if stage == "A" else 1200
    return dict(
        phase=phase,
        stage=stage,
        recipe="C",
        workers=61 if stage == "A" else 12,
        cores=64 if stage == "A" else 24,
        memory_gib=128 if stage == "A" else 48,
        tables=count,
        equal=650 if stage == "A" else 0,
        distinct_graphs=7350 if stage == "A" else count,
        reused=2000 if stage == "A" else 0,
        seconds=count / rate,
        wall_s=count / rate + 40,
        tables_s=rate,
        proposal_wall_s=count * per_table,
        extra_wall_s=0,
        wait_pct=1.0,
        mfu_pct=9.0,
        peak_gib=70.0,
    )


def test_rate_charges_producers_even_when_prefilled_and_includes_speculative_work(
    cost: Any,
) -> None:
    trial = _trial(rate=200, per_table=0.60)
    data = cost.rate(dict(trial, extra_wall_s=100), packet_s=100)
    assert data.ceiling == pytest.approx(100.0)
    assert data.usd_s == pytest.approx(0.00186956)
    assert data.observed == 200.0
    assert data.cold == 100.0
    assert data.planning == 100.0
    assert cost.rate(_trial("C", rate=3), packet_s=455).usd_s == pytest.approx(0.00116796)
    for problem in (dict(cores=65), dict(tables_s=201), dict(wait_pct=math.nan), dict(equal=0)):
        with pytest.raises(ValueError, match="trial"):
            cost.rate(dict(trial, **problem), packet_s=100)


def test_slow_confirmation_limits_stage_counts_and_capacity_cannot_clear_the_mfu_gate(
    cost: Any,
) -> None:
    tests = [
        cost.rate(t, packet_s=t["wall_s"] + 8)
        for t in (
            _trial(rate=138),
            _trial(phase="slow", rate=112),
            _trial("B", "long25", 8.0),
            _trial("C", "long60", 2.5),
        )
    ]
    stages, total = cost.project(tests, 1250)
    assert [r["phase"] for r in stages] == ["slow", "long25", "long60"]
    assert [r["allocated_usd"] for r in stages] == pytest.approx([900.0, 157.5, 67.5])
    assert total["reserved_usd"] == 125.0
    for r in stages:
        assert r["tables"] % 200 == 0
        assert r["cold_seconds"] >= 180
        assert r["tables"] == 200 * int(
            (r["allocated_usd"] / r["usd_s"] - r["cold_seconds"]) * r["rate"] / 200
        )
        assert r["tables"] == r["graphs"] + r["additional_draws"] + r["equal"]
    assert total["tables"] > 50_000_000
    assert total["within_budget"]
    assert total["wait_passed"]
    assert not total["mfu_passed"]
    assert not total["qualified"]
    _, worst = cost.project(tests, 1250, slowdown=0.15)
    assert worst["tables"] < 50_000_000
    assert not worst["within_budget"]
    assert cost.minimum(tests) <= 1250
    assert cost.minimum(tests) > 900
    with pytest.raises(ValueError, match="stages"):
        cost.project(tests[:-1], 1250)
    assert cost.project(tests, 900)[1]["tables"] < total["tables"]


def test_exact_campaign_counts_and_upper_seed_exclusive(cost: Any) -> None:
    audit = import_module("graph_supply_audit.exposure")
    p = [
        dict(stage="A", tables=49_000_000, additional_draws=9_800_000),
        dict(stage="B", tables=1_000_000, additional_draws=0),
        dict(stage="C", tables=200_000, additional_draws=0),
    ]
    outputs = audit.inventory(p)
    assert sum(r["tables"] for r in outputs) == cost.TARGET
    assert [r["tables"] for r in outputs] == [48_800_000, 1_000_000, 200_000]
    assert [r["equal"] for r in outputs] == [3172000, 0, 0]
    assert outputs[0]["estimated_additional_draws"] == 9760000
    assert outputs[0]["seed_begin"] == 2**31
    assert outputs[2]["seed_end_exclusive"] <= 2**32
    for i, r in enumerate(outputs):
        assert (
            r["estimated_fresh_graphs"] + r["estimated_additional_draws"] + r["equal"]
            == r["tables"]
        )
        assert r["classification"] + r["regression"] == r["tables"]
        if i:
            assert outputs[i - 1]["seed_end_exclusive"] == r["seed_begin"]
    p[0]["tables"] = 47_000_000
    with pytest.raises(ValueError, match="50M"):
        audit.inventory(p)


def test_one_sided_work_correction_never_speeds_up_an_expensive_trial(cost: Any) -> None:
    audit = import_module("graph_supply_audit.exposure")
    sample = _trial()
    expected = audit.expected("C", 4096)
    for factor, speed in ((0.75, 75), (1.2, 100)):
        sample["flops"] = round(expected * factor * sample["tables"])
        observation, row = audit.normalize(sample, 150.0)
        assert observation.planning == pytest.approx(speed)
        assert observation.observed == pytest.approx(100.0)
        assert row["conservative"] == observation.planning
        assert row["packet"] == pytest.approx(sample["tables"] / 150)
        assert observation.cold == pytest.approx(row["packet"] * min(1.0, factor))
        assert row["conservative_packet"] == observation.cold
    data = [
        audit.exposure(dict(tables=50_000_000, stage="A", cap=4096), r)
        for r in ("M", "L", "C", "D")
    ]
    assert all(0 < r["width_512"] < r["width_ge_256"] < r["width_ge_128"] for r in data)
    assert all(data[i - 1]["width_ge_128"] > data[i]["width_ge_128"] for i in range(1, len(data)))


def test_ram_limit_changes_the_price_without_shrinking_the_workload(cost: Any) -> None:
    pool = import_module("graph_supply.variable_pool")
    budget = import_module("graph_supply.gpu_budget")
    for label, seed in (("ramC", 36745), ("ramC2", 36746), ("ramC3", 36747)):
        case = pool.configuration(label)
        assert case.count == 40000
        assert case.seed == seed
        assert case.recipe == "C"
        assert case.workers == 61
        assert case.offset >= 2**31
        assert budget.resources(label)["memory"] == (65536, 65536)
        assert budget.maximum_usd(label) < 2
    new = cost.rate(dict(_trial(), memory_gib=64), packet_s=150.0)
    old = cost.rate(_trial(), packet_s=150.0)
    assert old.usd_s - new.usd_s == pytest.approx(64 * 0.00000222)
    for invalid in ("0", "-1", "1.5"):
        with pytest.raises(ValueError, match="invalid"):
            cost.rate(dict(_trial(), memory_gib=invalid), packet_s=150.0)


def test_a_large_prefill_cannot_pass_sustained_supply_if_workers_are_too_slow(
    cost: Any,
) -> None:
    trials = [
        cost.rate(dict(t, mfu_pct=32.0), packet_s=t["wall_s"] + 8)
        for t in (
            _trial(rate=200, per_table=0.61),
            _trial("B", "long25", 8.0),
            _trial("C", "long60", 2.5),
        )
    ]
    assert trials[0].wait_pct == 1
    assert trials[0].ceiling == 100
    assert trials[0].wait_floor_pct == pytest.approx(50.5)
    assert trials[1].wait_floor_pct == 0
    _, plan = cost.project(trials, 5000)
    assert plan["within_budget"]
    assert plan["mfu_passed"]
    assert plan["peak_passed"]
    assert plan["observed_wait_passed"]
    assert not plan["wait_passed"]
    assert not plan["qualified"]
    assert plan["tables"] > cost.TARGET
    assert plan["scheduled_limit"] == cost.TARGET
    _, limited = cost.project(trials, 100)
    assert limited["scheduled_limit"] == limited["tables"] < cost.TARGET


def test_price_the_longer_first_stage_only_with_matching_later_laws(cost: Any) -> None:
    trials = [
        cost.rate(t, packet_s=t["wall_s"] + 8)
        for t in (
            dict(_trial(rate=120), recipe="C1024"),
            _trial("B", "long25", 8.0),
            _trial("C", "long60", 2.5),
        )
    ]
    assert cost.minimum(trials) < 1250
    with pytest.raises(ValueError, match="stages"):
        cost.project([replace(trials[0], recipe="D"), *trials[1:]], 1250)
