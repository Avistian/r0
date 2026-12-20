"""Cross-stage projections must account for both temporary and sustained shortfalls."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def cost(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.schedule_cost")


def test_sustained_capacity_is_binding_even_if_every_finite_queue_was_full(cost: Any) -> None:
    base = cost.window_budget.envelope.Measurement(
        "linked", "A", 53, 56, 48, 12000, 120, 157, 212, 200
    )
    forecast = dict(cores=52, active_s=1200, elapsed_s=1200, ceiling=90, startup_s=26)
    charged, loss = cost.early(base, forecast)
    assert charged.workers == 49
    assert charged.cores == 52
    assert charged.seconds == pytest.approx(12000 / (90 * 0.99))
    assert charged.packet_s == pytest.approx(charged.seconds + 37)
    assert loss == pytest.approx(10.9)
    delayed = dict(forecast, elapsed_s=1500, startup_s=78)
    replacement, stalled = cost.early(base, delayed)
    assert stalled == pytest.approx(20.8)
    assert replacement.seconds == pytest.approx(150 / 0.99)
    assert replacement.packet_s == pytest.approx(replacement.seconds + 78)
    with pytest.raises(ValueError, match="capacity"):
        cost.early(base, dict(forecast, ceiling=1000))


def test_long_stages_charge_the_worst_supported_wait_and_largest_fill_time(cost: Any) -> None:
    base = cost.window_budget.envelope.Measurement(
        "long25", "B", 16, 24, 48, 2400, 300, 330, 18, 2100
    )
    row = dict(
        stage="B",
        workers=16,
        service_stress=1,
        target_pct=16,
        wait_pct=0.1,
        floor_pct=0,
        startup_s=15,
    )
    records = [
        dict(row, workload="initial", wait_pct=1),
        dict(row, workload="heavy", floor_pct=4.5),
        dict(row, workload="tail", startup_s=88),
        dict(row, workload="measured", wait_pct=0.2),
        dict(row, workload="initial", service_stress=1.2, wait_pct=9),
        dict(row, workload="heavy", target_pct=50, wait_pct=27),
    ]
    adjusted, loss = cost.later(base, records, 16, 1)
    assert loss == pytest.approx(1 + 4.5 * 0.99)
    assert adjusted.seconds == pytest.approx(base.seconds / (1 - 0.045) / 0.99)
    assert adjusted.packet_s - adjusted.seconds == pytest.approx(88)
    for wrong in (records[1:], records + records[:1], [dict(r, workers=12) for r in records]):
        with pytest.raises(ValueError, match="later trials"):
            cost.later(base, wrong, 16, 1)


def test_an_affordable_projection_is_rejected_if_any_stage_misses_wait(cost: Any) -> None:
    for position in range(3):
        losses = [2.0, 2.0, 2.0]
        losses[position] = 5.0
        assert not cost.possible(900, losses)
    assert cost.possible(1249, [4.99, 1, 2])
    assert not cost.possible(1251, [1, 2, 1])
    for incomplete in ([1, 2], [1, float("nan"), 1], [0, -1, 0]):
        with pytest.raises(ValueError, match="stage gates"):
            cost.possible(1000, incomplete)


def test_price_keeps_50m_slots_even_when_an_inexpensive_plan_has_excessive_wait(cost: Any) -> None:
    base = cost.window_budget.envelope.Measurement(
        "linked", "A", 53, 56, 48, 12000, 120, 157, 212, 200
    )
    b = cost.window_budget.envelope.Measurement("long25", "B", 16, 24, 48, 2400, 300, 330, 18, 2100)
    c = cost.window_budget.envelope.Measurement("long60", "C", 12, 24, 48, 1200, 400, 440, 6, 2500)
    stages = [base, b, c]
    counts = dict(A=49057200, B=822400, C=120400)

    def nominal(n: int) -> dict[str, int]:
        return dict(tables=n, groups=n, cells=n * 200, flops=n * 1000)

    trials = {r.stage: nominal(r.tables) for r in stages}
    windows = {
        r.stage: [
            nominal(min(r.tables, counts[r.stage] - i)) for i in range(0, counts[r.stage], r.tables)
        ]
        for r in stages
    }
    spec = dict(cores=54, active_s=1200, elapsed_s=1200, ceiling=120, startup_s=26)
    slow = dict(spec, elapsed_s=1510)
    policy = dict(scenario="budget", cores=54)
    alternatives = list(cost.price(policy, base, spec, slow, [(b, 1.0), (c, 1.0)], trials, windows))
    assert len(alternatives) == 3
    assert [r["slowdown_pct"] for r in alternatives] == [0, 10, 20]
    assert alternatives[0]["total_usd"] < alternatives[-1]["total_usd"]
    assert all(r["reduced_usd"] < r["total_usd"] for r in alternatives)
    assert all(r["warm_wait_pct"] > 5 and r["a_wait_pct"] < 5 for r in alternatives)
    assert alternatives[0]["total_usd"] < 1250
    assert alternatives[0]["within_cost_and_wait"] is True
    assert alternatives[0]["warm_within_cost_and_wait"] is False
    assert alternatives[0]["margin"] == pytest.approx(1250 - alternatives[0]["total_usd"])
    windows["B"].pop()
    with pytest.raises(ValueError, match="inventory"):
        list(cost.price(policy, base, spec, slow, [(b, 1.0), (c, 1.0)], trials, windows))


def test_incomplete_or_duplicate_rates_are_refused(cost: Any) -> None:
    rows = [
        dict(cores=cores, scenario=scenario, rate=rate)
        for scenario in ("trace", "pilot", "budget", "cpu10", "cpu20")
        for cores in (44, 48, 50, 52, 54, 56)
        for rate in ("warm", "charged")
    ]
    assert len(cost.groups(rows)) == 30
    for damaged in (rows[:-1], [*rows, rows[0]], [*rows, dict(rows[0], cores=41)]):
        with pytest.raises(ValueError, match="rate"):
            cost.groups(damaged)


def test_clock_snapshot_cannot_be_substituted_for_another_live_trial(cost: Any) -> None:
    base = cost.window_budget.envelope.Measurement(
        "long25", "B", 16, 24, 48, 2400, 300, 330, 18, 2100
    )
    records = [
        dict(workload=name, sha256=f"{i:064x}")
        for i, name in enumerate(("measured", "initial", "heavy", "tail"))
    ]
    first = dict(
        workload="original",
        stage="B",
        workers="16",
        tables="2400",
        actual_wait_pct="0.5",
        target_pct="",
    )
    receipt = dict(measurements_sha256=records[0]["sha256"])
    cost.check_source(base, records, first, receipt)
    for wrong in (records[:-1], records[1:] + records[:1], records + records[:1]):
        with pytest.raises(ValueError, match="source"):
            cost.check_source(base, wrong, first, receipt)
    with pytest.raises(ValueError, match="source"):
        cost.check_source(base, records, dict(first, tables="1200"), receipt)
    with pytest.raises(ValueError, match="source"):
        cost.check_source(base, records, first, dict(measurements_sha256="b" * 64))


def test_a_deeper_buffer_changes_only_the_ordering_clock(cost: Any) -> None:
    base = cost.window_budget.envelope.Measurement(
        "long25", "B", 16, 24, 48, 2400, 300, 330, 18, 2100
    )
    rows = [
        dict(
            stage="B",
            workers="16",
            target_pct="16.5",
            service_stress=factor,
            workload=label,
            actual_wait_pct="",
            groups="80",
            tables="2400",
            learner_s="300",
            service_s="3600",
            worker_capacity="10.66666667",
            demand="8",
            floor_pct="0",
            service_multiplier="1.1",
            elapsed_s="325",
            wait_pct="7.692307692",
            startup_s="30",
        )
        for factor in ("1", "1.2")
        for label in ("initial", "heavy", "tail", "measured")
    ]
    buffered = [
        dict(r, pages="48", buffer_gib="4.875", elapsed_s="312.5", wait_pct="4", startup_s="40")
        for r in rows
    ]
    clocks = cost.buffered(base, rows, buffered, 48)
    priced, stalled = cost.later(base, clocks, 16.5, 1)
    assert stalled == pytest.approx(4.96)
    assert priced.seconds == pytest.approx(300 / 0.9504)
    assert priced.packet_s - priced.seconds == pytest.approx(40)
    for change in (
        dict(stage="C"),
        dict(workers="17"),
        dict(pages="16"),
        dict(buffer_gib="0"),
        dict(actual_wait_pct="0.5"),
        dict(tables="2399"),
        dict(service_s="3000"),
        dict(elapsed_s="300"),
        dict(wait_pct="0"),
        dict(service_stress="1.2"),
    ):
        with pytest.raises(ValueError, match="buffer"):
            cost.buffered(base, rows, [dict(buffered[0], **change), *buffered[1:]], 48)
    with pytest.raises(ValueError, match="buffer"):
        cost.buffered(base, rows, buffered + buffered[:1], 48)
    with pytest.raises(ValueError, match="buffer"):
        cost.buffered(base, rows, buffered, 96)
