"""Separate cost scenarios for the measured small model and three stage-specific rates."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def needs(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.requirements")


def test_budget_uses_active_and_whole_worker_clocks_separately(needs: Any) -> None:
    h = dict(tables=1000, flops=312e12 * 1.2, active_s=12, model_s=10, worker_s=20)
    row = needs.project(h, capacity=75, target=50000)
    assert row["active_usd"] == pytest.approx(0.00169196 * 600)
    assert row["repeat_worker_usd"] == pytest.approx(0.00169196 * 1000)
    assert row["supply_usd"] == pytest.approx(0.00169196 * 50000 / 75)
    assert row["wait_limit_tps"] == pytest.approx(95)
    assert row["mfu30_tps"] == pytest.approx(250)
    assert row["mfu50_tps"] == pytest.approx(1250 / 3)
    assert row["supply_gain_for_wait"] == pytest.approx(95 / 75)
    assert row["supply_gain_for_mfu30"] == pytest.approx(250 / 75)
    assert row["model_gain_for_mfu30"] == pytest.approx(2.5)
    assert row["worker_mfu"] == pytest.approx(0.06)


def test_tall_stages_are_priced_independently(needs: Any) -> None:
    rows: list[dict[str, Any]] = []
    for i, stage in enumerate("ABC"):
        n = needs.plan.COUNTS[i]
        h = dict(tables=n, flops=312e12, active_s=(i + 1) * n, model_s=n, worker_s=4 * n)
        rows.append(dict(stage=stage, hardware=h, ideal_supply=dict(capacity_tps=100)))
    result = needs.project_run(rows)
    assert len(result) == 3
    assert sum(r["target"] for r in result) == 50000000
    expected = [49057200, 2 * 822400, 3 * 120400]
    assert [r["active_usd"] for r in result] == pytest.approx([s * 0.00169196 for s in expected])
    for invalid in (rows[:2], rows[::-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError, match="stages"):
            needs.project_run(invalid)
    rows[-1]["hardware"]["tables"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        needs.project_run(rows)


def test_fail_on_inconsistent_clocks_or_missing_service(needs: Any) -> None:
    h = dict(tables=1000, flops=312e12, active_s=12, model_s=10, worker_s=20)
    for change in (
        {"worker_s": 11},
        {"active_s": 8},
        {"flops": 0},
        {"tables": -1},
        {"model_s": float("nan")},
    ):
        with pytest.raises(ValueError, match="invalid"):
            needs.project(dict(h, **change), capacity=80, target=5000)
    with pytest.raises(ValueError, match="invalid"):
        needs.project(h, capacity=0, target=5000)
