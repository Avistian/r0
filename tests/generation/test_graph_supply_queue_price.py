"""Queue projections must include exposed stalls without double-counting worker time."""

import math
import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.queue_price")


def measured(model: Any) -> Any:
    return model.window_budget.envelope.Measurement(
        "linked", "A", 53, 56, 48, 12000, 120, 165, 150, 225.0
    )


def test_use_full_timed_span_and_larger_of_two_startup_costs(model: Any) -> None:
    base = measured(model)
    row = model.adjust(
        base, 52000, workers=49, tables=120000, active=1020, elapsed=1250, startup=60
    )
    assert row.seconds == 125
    assert row.packet_s - row.seconds == 60
    assert row.ceiling == pytest.approx(49 * 120000 / 52000)
    assert row.cores == 52
    assert row.workers == 49
    window = dict(tables=12000, cells=12000, groups=12, flops=12000)
    price = model.window_budget.estimate(row, window, [window] * 4, mode="triple-A", slowdown=0.2)
    assert price["work_s"] == pytest.approx(600)
    assert price["refill_s"] == 60


def test_a_short_prefill_cannot_claim_faster_than_measured_or_sustained_supply(model: Any) -> None:
    base = measured(model)
    row = model.adjust(base, 61000, workers=49, tables=120000, active=900, elapsed=950, startup=29)
    assert row.seconds == 120
    assert row.packet_s - row.seconds == 45
    assert row.ceiling == pytest.approx(49 * 120000 / 61000)
    window = dict(tables=12000, cells=12000, groups=12, flops=12000)
    price = model.window_budget.estimate(row, window, [window], mode="triple-A", slowdown=0)
    assert price["work_s"] == pytest.approx(6100 / 49)


def test_increasing_paid_time_must_not_erase_a_queue_failure(model: Any) -> None:
    assert model.wait(950, 1000, 0) == pytest.approx(5)
    assert model.wait(950, 1000, 1) == pytest.approx(5.95)
    assert model.wait(1000, 1000, 1) == pytest.approx(1)
    assert model.wait(1000, 1000, 0) == 0


@pytest.mark.parametrize(
    "changes",
    [
        dict(elapsed=999),
        dict(active=0),
        dict(elapsed=math.nan),
        dict(workers=54),
        dict(service=0),
        dict(startup=-1),
        dict(tables=10000),
        dict(loss=100),
    ],
)
def test_bad_calendar_cannot_make_a_cheaper_price(
    model: Any, changes: dict[str, int | float]
) -> None:
    defaults: dict[str, int | float] = dict(
        tables=120000, active=1000, elapsed=1004, workers=49, service=57000, startup=32, loss=0
    )
    defaults.update(changes)
    with pytest.raises(ValueError, match="invalid|unsupported"):
        model.adjust(measured(model), **defaults)


def test_host_stress_uses_the_slower_of_observed_and_estimated_full_service(model: Any) -> None:
    base = measured(model)
    assert model.load_factor(base, 40000, 120000, 1.3, 1.1) == pytest.approx(1.06 * 1.3 * 1.1)
    assert model.load_factor(base, 60000, 120000, 1.3, 1.1) == pytest.approx(1.1)
    with pytest.raises(ValueError, match="host multiplier"):
        model.load_factor(replace(base, stage="B"), 60000, 120000, 1.3, 1.1)
    with pytest.raises(ValueError, match="host multiplier"):
        model.load_factor(base, 60000, 120000, 1.3, 0.5)


def test_trace_service_and_reserved_startup_survive_the_cost_projection(model: Any) -> None:
    class Replay:
        count = 120000
        gpu_total = 1000
        service = 50000

        def estimate(self, policy: Any, **kw: Any) -> dict[str, float]:
            assert policy.prime == 1200
            assert policy.release
            assert kw["prefill"]
            return dict(
                startup_seconds=60,
                reference_service_s=self.service * kw["factor"],
                service_s=self.service * kw["factor"] - 1,
                modeled_s=self.gpu_total * kw["gpu_factor"] + 20,
                max_wait_s=10,
                boundary_wait_s=4,
            )

    base = measured(model)
    row, adjusted = model.run_queue(Replay(), base, workers=49, factor=1.1, pace=1.2)
    assert row["active_s"] == 1200
    assert row["service_s"] == pytest.approx(55000)
    assert row["jitter_pct"] == 1
    assert row["queue_wait_pct"] == pytest.approx(100 * 20 / 1220)
    assert row["wait_pct"] == pytest.approx(100 * (1 - 1200 * 0.99 / 1220))
    assert adjusted.seconds == pytest.approx(122 / 0.99)
    assert adjusted.packet_s == pytest.approx(122 / 0.99 + 60)


def test_timed_replay_cannot_be_faster_than_prior_gpu_after_removing_wait(model: Any) -> None:
    assert model.pacing(measured(model), 120000, 1000, 1) == pytest.approx(1.188)
    assert model.pacing(measured(model), 120000, 1300, 1) == 1
    with pytest.raises(ValueError, match="calibration rate"):
        model.pacing(measured(model), 120000, 1000, -0.01)


def test_price_keeps_later_stages_and_reserve_under_loss_of_host_capacity(model: Any) -> None:
    base = measured(model)
    unit = dict(tables=12000, cells=12000, groups=12, flops=12000)
    windows = {stage: [unit] for stage in "ABC"}
    trials = {stage: unit for stage in "ABC"}
    b = replace(base, workers=16, cores=24, stage="B")
    c = replace(base, workers=12, cores=24, stage="C")
    results = list(model.prices((base, b, c), windows, trials))
    assert len(results) == 3
    assert [r["slowdown_pct"] for r in results] == [0, 10, 20]
    assert [r["total_usd"] for r in results] == sorted([r["total_usd"] for r in results])
    for r in results:
        assert r["total_usd"] == pytest.approx(sum(r[k + "_usd"] for k in "abc"))
        assert r["total_usd"] > r["smaller_host_usd"] > r["a_usd"]
        assert r["margin_1250"] == pytest.approx(1250 - r["total_usd"])
        assert r["net_a_tables_s"] == pytest.approx(
            12000 / (180 + 120 * (1 + r["slowdown_pct"] / 100))
        )


def test_graph_forecast_retains_every_position_and_never_uses_equal_above_A(model: Any) -> None:
    rows = [
        dict(tables="40000", equal="2600", distinct_graphs="30000", reused="7400", max_uses="4")
        for _ in range(3)
    ]
    result = model.draws(rows)
    assert result["trace_graphs"] == 90000
    assert result["projected_graphs"] == 49057200 * 3 / 4 + 942800
    assert result["projected_equal"] == 3188718
    assert sum(result["projected_" + k] for k in ("equal", "graphs", "reused")) == 50000000
    rows[0]["reused"] = "7399"
    with pytest.raises(ValueError, match="full-window"):
        model.draws(rows)


def test_inline_and_posthoc_controls_are_alternatives_and_never_multiplied(model: Any) -> None:
    base = dict(delivered=10000, cpu_s=90, service_s=100)
    repeat = dict(base, service_s=95)
    masked = dict(base, service_s=110)
    actual = dict(base, service_s=120)
    assert model.control_floor(base, repeat, [masked], actual, 1.2) == pytest.approx(110 / 95 * 1.2)
    assert model.control_floor(base, repeat, [masked], actual, 1.05) == pytest.approx(120 / 95)
    with pytest.raises(ValueError, match="unmatched CPU cycle"):
        model.control_floor(base, repeat, [masked], dict(actual, delivered=8000), 1.2)
    with pytest.raises(ValueError, match="selection overhead"):
        model.control_floor(base, repeat, [masked], actual, 0.9)


def test_roundoff_in_a_long_trace_cannot_create_negative_wait(model: Any) -> None:
    assert model.wait(math.nextafter(900.0, math.inf), 900.0, 0) == 0
    with pytest.raises(ValueError, match="invalid active"):
        model.wait(900.0001, 900.0, 0)
