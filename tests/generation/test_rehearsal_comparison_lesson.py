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
