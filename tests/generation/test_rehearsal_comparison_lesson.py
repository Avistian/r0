"""Prevent overstatement of the comparison and the observed hourly bill."""

import hashlib
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    return import_module("comparison_lesson")


def test_costs_only_include_the_named_jobs_with_full_hour_coverage(lesson: Any) -> None:
    jobs = [
        dict(
            job=k,
            worker_modeled_usd=1,
            exit_code=0,
            utc="2026-12-21T16:01:00+00:00",
            worker_seconds=90,
        )
        for k in ("a", "b")
    ]
    bill: dict[str, Any] = dict(
        posted_usd=dict(a="1.02", b="1.04", other="0.5", staging="0.10"),
        total="2.66",
        end_exclusive="2026-12-21T17:00:00+00:00",
        start="2026-12-21T16:00:00+00:00",
        status="NOT_SETTLED",
    )
    receipt = lesson.charges(jobs, bill)
    assert receipt["posted"] == pytest.approx(2.06)
    assert receipt["ratio"] == pytest.approx(1.03)
    assert receipt["extra"] == pytest.approx(0.5)
    assert receipt["staging"] == pytest.approx(0.1)
    assert receipt["status"] == "NOT_SETTLED"
    jobs[1]["utc"] = "2026-12-21T16:59:30+00:00"
    assert lesson.charges(jobs, bill)["ratio"] is None
    del bill["posted_usd"]["b"]
    bill["total"] = "1.62"
    assert lesson.charges(jobs, bill)["ratio"] is None
    with pytest.raises(ValueError, match="bill"):
        lesson.charges(jobs, dict(bill, total="7.23"))


def test_reject_modified_aggregate(lesson: Any, tmp_path: Path) -> None:
    path = tmp_path / "anchors.csv"
    raw = b"arm,updates\ncontrol,6619\n"
    path.write_bytes(raw)
    sealed = {path.name: hashlib.sha256(raw).hexdigest()}
    assert lesson.csv_rows(tmp_path, sealed, "anchors") == [dict(arm="control", updates="6619")]
    path.write_bytes(raw + b"oops")
    with pytest.raises(ValueError, match="modified"):
        lesson.csv_rows(tmp_path, sealed, "anchors")


def test_two_run_endpoints_must_use_the_expected_grid(lesson: Any) -> None:
    with pytest.raises(ValueError, match="grid"):
        lesson.check_reference([dict(tables="0"), dict(tables="1000000")], "control")
    with pytest.raises(ValueError, match="grid"):
        lesson.check_reference([dict(tables="0")] * 81, "rising")


def test_apply_supply_within_each_stage_before_adding_overhead_and_billing(lesson: Any) -> None:
    def stage(peak: float, cpu: float) -> dict[str, float]:
        return dict(
            at_30_usd=peak / 0.3, supply_floor_usd=cpu, active_usd=40, budgeted_worker_usd=42
        )

    costs = [stage(60, 300), stage(30, 10), stage(90, 10)]
    reading = lesson.feasibility(costs, 1.1, 900, 0.3)
    # Stage A is CPU limited. The two other stages are compute limited.
    assert reading["compute"] == pytest.approx(600)
    assert reading["overlap"] == pytest.approx(700)
    assert reading["overhead"] == pytest.approx(6)
    assert reading["billed"] == pytest.approx(776.6)
    assert reading["break_even"] == pytest.approx(120 / (900 / 1.1 - 306))
    assert reading["budget"] == 900
    assert lesson.feasibility(costs, 1.1, 450, 0.3)["break_even"] is None
    assert lesson.feasibility(costs, None, 900, 0.5)["billed"] is None
    with pytest.raises(ValueError, match="price"):
        lesson.feasibility(costs, -1, 900, 0.5)
    with pytest.raises(ValueError, match="price"):
        lesson.feasibility(costs[:2], 1.1, 900, 0.5)


def test_compare_work_only_at_observed_points_and_charge_whole_attempts(lesson: Any) -> None:
    points = [dict(tables=i * 3, updates=i) for i in range(4)]
    windows = [dict(stage=s, tables=3, mean_rows=4, mean_cells=17 / 3, active_s=1.5) for s in "AAB"]
    dimensions = [
        dict(stage=s, rows=n * 12, cells=n * 17) for s, n in zip("AB", [2, 1], strict=True)
    ]
    timings = [dict(stage="A", active_s=3), dict(stage="B", active_s=1.5)]
    jobs = [
        dict(stage="A", exit_code=1, delivered=0, worker_modeled_usd=0.2),
        dict(stage="A", exit_code=0, delivered=6, worker_modeled_usd=0.6),
        dict(stage="B", exit_code=0, delivered=3, worker_modeled_usd=0.4),
    ]
    amounts = lesson.effort(points, windows, timings, dimensions, jobs)
    assert [row["cells"] for row in amounts] == [0, 17, 34, 51]
    assert [row["active_s"] for row in amounts] == [0, 1.5, 3.0, 4.5]
    assert [row["updates"] for row in amounts] == [0, 1, 2, 3]
    assert amounts[0]["worker_usd"] == 0
    assert amounts[1]["worker_usd"] is None
    assert amounts[2]["worker_usd"] == pytest.approx(0.8)
    assert amounts[3]["worker_usd"] == pytest.approx(1.2)
    with pytest.raises(ValueError, match="account"):
        lesson.effort(points, windows, timings, dimensions, jobs[:-1])
    with pytest.raises(ValueError, match="account"):
        lesson.effort(
            points, windows, timings, [*dimensions[:1], dict(dimensions[1], cells=19)], jobs
        )
    with pytest.raises(ValueError, match="account"):
        lesson.effort(points, windows, timings, dimensions, [dict(jobs[0], delivered=3), *jobs[1:]])
    with pytest.raises(ValueError, match="account"):
        lesson.effort(
            points,
            windows,
            timings,
            dimensions,
            [dict(jobs[0], worker_modeled_usd=float("nan")), *jobs[1:]],
        )


def test_split_swap_preserves_exits_and_recounts_full_validation_periods(lesson: Any) -> None:
    costs = [
        dict(
            stage=s,
            target=10000,
            observed=1000,
            observed_steps=500,
            active_s=100,
            active_usd=1,
            budgeted_worker_usd=1.6,
            fast_check_s=5,
            projected_checks=1,
            exit_s=15,
        )
        for s in "ABC"
    ]
    baseline = lesson.reweight(costs, [10000] * 3, 1.1)
    assert baseline["worker"] == pytest.approx(4.8)
    assert baseline["posted_estimate"] == pytest.approx(5.28)
    assert baseline["checks"] == 3
    # Half of one validation period in each of B and C rounds down separately.
    swapped = lesson.reweight(costs, [20000, 5000, 5000], None)
    assert swapped["checks"] == 2
    assert swapped["worker"] == pytest.approx(4.75)
    assert swapped["by_stage"] == pytest.approx([3.05, 0.85, 0.85])
    assert swapped["posted_estimate"] is None
    with pytest.raises(ValueError, match="allocation"):
        lesson.reweight(costs, [10000, 10000, 8000], 1)
    with pytest.raises(ValueError, match="allocation"):
        lesson.reweight(costs, [30000, 0, 0], 1)
    with pytest.raises(ValueError, match="allocation"):
        lesson.reweight([dict(costs[0], projected_checks=0), *costs[1:]], [10000] * 3, 1)
    with pytest.raises(ValueError, match="allocation"):
        lesson.reweight([dict(costs[0], budgeted_worker_usd=0.1), *costs[1:]], [10000] * 3, 1)


def test_attempts_share_the_rising_ceiling_but_do_not_calibrate_its_speed(lesson: Any) -> None:
    def report(key: str, amount: str, *items: tuple[str, str]) -> dict[str, Any]:
        return dict(
            status="NOT_SETTLED",
            total=amount,
            reserved_usd=key,
            posted_usd=dict(items),
            end_exclusive="2026-12-22T00:00:00+00:00",
        )

    first = report("67", "26", ("train", "25"), ("check", "1"))
    second = report("131.94782008", "61", ("rise-a-010-v4", "61"))
    stops = [
        report("6.04559264", "1", ("rise-a-010", "0.1"), ("rise-a-130", "0.9")),
        report("6.04559264", "2", ("rise-a-010-v2", "0.2"), ("rise-a-130-v2", "1.8")),
        report("5.96099464", "1.5", ("rise-a-010-v3", "0.2"), ("rise-a-130-v3", "1.3")),
    ]
    total = lesson.campaign_costs(first, second, *stops)
    assert total["control"]["posted"] == 26
    assert total["rising"]["posted"] == 65.5
    assert total["rising"]["reserved"] == 150
    assert total["rising"]["stopped"] == 4.5
    with pytest.raises(ValueError, match="campaign"):
        lesson.campaign_costs(first, dict(second, reserved_usd="131.94782009"), *stops)
    with pytest.raises(ValueError, match="campaign"):
        lesson.campaign_costs(first, second, *reversed(stops))
    with pytest.raises(ValueError, match="campaign"):
        lesson.campaign_costs(first, second, *stops[:-1], dict(stops[-1], total="1"))


def test_supply_bound_changes_only_time_spent_on_refusals(lesson: Any) -> None:
    timing = dict(tables=1000, workers=60, capacity_tps=100, learner_tps=200)
    demand = dict(measured=1000, mfu30_tps=400, mfu50_tps=2000 / 3)
    costs = [
        dict(accepted=600, cpu_s=200, refused_cpu_s=100),
        dict(accepted=400, cpu_s=400, refused_cpu_s=300),
    ]
    baseline = lesson.service(timing, demand, costs, 0)
    assert baseline["capacity"] == 100
    assert baseline["wait_floor"] == 0.5
    assert baseline["supply_mfu"] == pytest.approx(0.075)
    half = lesson.service(timing, demand, costs, 0.5)
    assert half["capacity"] == 150
    assert half["wait_floor"] == 0.25
    ceiling = lesson.service(timing, demand, costs, 1)
    assert ceiling["capacity"] == 300
    assert ceiling["wait_floor"] == 0
    assert ceiling["supply_mfu"] == pytest.approx(0.225)
    for altered, portion in (
        (costs, 1.01),
        (costs, -0.01),
        (costs[:1], 0),
        ([dict(costs[0], cpu_s=210), costs[1]], 0),
        ([dict(costs[0], refused_cpu_s=201), costs[1]], 0.25),
    ):
        with pytest.raises(ValueError, match="supply"):
            lesson.service(timing, demand, altered, portion)


def test_budget_count_scales_each_stage_and_keeps_three_exits(lesson: Any) -> None:
    costs = [
        dict(
            stage=s,
            target=n,
            observed=100000,
            observed_steps=1,
            active_s=n / 50000,
            active_usd=n / 50000,
            budgeted_worker_usd=n / 50000 + 1,
            fast_check_s=2,
            projected_checks=0,
            exit_s=1,
        )
        for s, n in zip("ABC", [45000000, 3500000, 1500000], strict=True)
    ]
    half = lesson.ceiling(costs, 1, 503)
    assert half["counts"] == [22_500_000, 1_750_000, 750_000]
    assert half["bill"] == pytest.approx(503)
    assert sum(lesson.ceiling(costs, 1, 502)["counts"]) == 24_900_000
    assert sum(lesson.ceiling(costs, 2, 1006)["counts"]) == 25_000_000
    assert sum(lesson.ceiling(costs, 1, 1250)["counts"]) == 50_000_000
    assert lesson.ceiling(costs, None, 1250) is None
    with pytest.raises(ValueError, match="no run of at least one million fits"):
        lesson.ceiling(costs, 1, 1)
    with pytest.raises(ValueError, match="invalid budget scenario"):
        lesson.ceiling(costs[:-1], 1, 503)
    for r, n in zip(costs, [49057200, 822400, 120400], strict=True):
        r.update(
            target=n, active_s=n / 50000, active_usd=n / 50000, budgeted_worker_usd=n / 50000 + 1
        )
    small = lesson.ceiling(costs, 1, 23.1)
    assert sum(small["counts"]) == 1_000_000
    assert all(x % 200 == 0 for x in small["counts"])


def test_long_stages_are_distinct_from_long_tables_and_coverage_is_conditional(lesson: Any) -> None:
    costs: list[dict[str, Any]] = []
    sizes: list[dict[str, Any]] = []
    for s, base, n, over4, over25, over50 in (
        ("A", 45_000_000, 900_000, 0, 0, 0),
        ("B", 3_500_000, 70_000, 35_000, 0, 0),
        ("C", 1_500_000, 30_000, 21_000, 6_000, 1_500),
    ):
        costs.append(
            dict(
                stage=s,
                target=base,
                observed=n,
                observed_steps=100,
                active_s=base / 50000,
                active_usd=base / 50000,
                budgeted_worker_usd=base / 50000 + 3,
                fast_check_s=2,
                projected_checks=1,
                exit_s=1,
            )
        )
        sizes.append(
            dict(
                stage=s,
                tables=n,
                over_4096=over4,
                over_25000=over25,
                over_50000=over50,
            )
        )
    grid = lesson.coverage(costs, sizes, 1.1)
    assert len(grid) == 100
    assert grid[0]["counts"] == [49_950_000, 35_000, 15_000]
    assert grid[0]["checks"] == 1
    assert grid[0]["posted_estimate"] == pytest.approx(1005 * 1.1)
    assert grid[99]["counts"] == [45_000_000, 3_500_000, 1_500_000]
    assert grid[99]["checks"] == 3
    assert grid[99]["posted_estimate"] == pytest.approx(1009 * 1.1)
    for i, row in enumerate(grid, 1):
        a, b, c = row["counts"]
        assert a + b + c == 50_000_000
        assert 3 * b == 7 * c
        assert b + c == i * 50_000
        assert row["over_4096"] == 28_000 * i
        assert row["over_25000"] == 3_000 * i
        assert row["over_50000"] == 750 * i
    assert lesson.coverage(costs, sizes, None)[0]["posted_estimate"] is None
    for bad in (dict(tables=1), dict(over_50000=6001), dict(stage="B"), dict(over_4096=42000)):
        with pytest.raises(ValueError, match="coverage"):
            lesson.coverage(costs, [*sizes[:2], dict(sizes[2], **bad)], 1)
    with pytest.raises(ValueError, match="coverage"):
        lesson.coverage(costs, [sizes[0], dict(sizes[1], over_25000=20), sizes[2]], 1)
