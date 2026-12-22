"""What would fifty million tables cost at the observed small-model pace?"""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal", *sys.path])
    return import_module("rehearsal_lesson")


def measurement(stage: str, n: int, seconds: float) -> dict[str, str]:
    return dict(
        stage=stage,
        tables=str(n),
        model_s=str(seconds / 2),
        active_s=str(seconds * 0.75),
        worker_s=str(seconds),
        flops=str(n * 3120000000000),
        capacity_tps="20.0",
    )


def test_projection_compares_cpu_capacity_with_scheduled_medium_work(lesson: Any) -> None:
    points = [
        measurement("A", 981200, 8000),
        measurement("B", 16400, 2700),
        measurement("C", 2400, 920),
    ]
    rows = lesson.pace(points)
    assert [r["planned"] for r in rows] == [49057200, 822400, 120400]
    for actual, scaled in zip(points, rows, strict=True):
        assert scaled["demand_30"] == pytest.approx(30)
        assert scaled["demand_50"] == pytest.approx(50)
        assert scaled["supply_factor_30"] == pytest.approx(1.5)
        assert scaled["worker_usd"] == pytest.approx(
            float(actual["worker_s"]) / int(actual["tables"]) * scaled["planned"] * 0.00169196
        )
        assert scaled["active_usd"] == pytest.approx(scaled["worker_usd"] * 0.75)
        assert scaled["model_usd"] == pytest.approx(scaled["worker_usd"] * 0.50)


def test_no_projection_from_a_partial_stage_or_reversed_clocks(lesson: Any) -> None:
    assert not lesson.pace([measurement("A", 900000, 6000)])
    rows = [
        measurement("A", 981200, 8000),
        measurement("B", 16400, 1000),
        measurement("C", 2400, 400),
    ]
    rows[-1]["worker_s"] = "50"
    with pytest.raises(ValueError, match="clock"):
        lesson.pace(rows)
