"""Projection prices the complete live path and separates test credit from training."""

import math
import sys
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
