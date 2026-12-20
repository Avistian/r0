"""Price the fixed sequence of real windows before deciding whether to train."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.window_budget")


def test_extra_work_uses_the_largest_ratio_once_and_never_credits_shorter_windows(
    study: Any,
) -> None:
    base = dict(tables=1000, groups=10, cells=9000, flops=30000)
    assert study.relative(base, base) == 1
    assert study.relative(dict(base, tables=100), base) == 10
    assert study.relative(dict(base, tables=3000, cells=8000), base) == 1
    assert study.relative(dict(base, cells=13500, groups=12, flops=15000), base) == 1.5
    with pytest.raises(ValueError, match="work"):
        study.relative(dict(base, cells=-3), base)


def test_nominal_windows_recover_the_existing_clock_including_a_short_tail(study: Any) -> None:
    m = study.envelope.Measurement("A-test", "A", 45, 48, 48, 10000, 100, 150, 180, 120)
    base = dict(tables=10000, groups=100, cells=1000000, flops=1200000000000000)
    tail = {k: v // 2 for k, v in base.items()}
    for mode in ("refill", "triple-A"):
        exp = study.envelope.price(m, 1005000, 120, mode=mode, slowdown=0.1, span=10000)
        actual = study.estimate(m, base, [base] * 100 + [tail], mode=mode, slowdown=0.1)
        for k in ("tables", "windows", "sessions", "setup_s", "refill_s", "work_s", "price"):
            assert actual[k] == pytest.approx(exp[k])
        raised = study.estimate(
            m, base, [base] * 100 + [dict(tail, groups=100)], mode=mode, slowdown=0.1
        )
        assert raised["work_s"] == pytest.approx(exp["work_s"] + 55)
        assert raised["price"] > exp["price"]


def test_session_boundary_respects_the_whole_chain_and_leaves_later_stages_unlinked(
    study: Any,
) -> None:
    base = dict(tables=10000, groups=100, cells=1000000, flops=1200000000000000)
    # Three 6,000-second windows and the 180-second startup fit in six hours.
    # A fourth cannot be added. Pay a fresh startup for the entire second chain.
    for stage in "ABC":
        m = study.envelope.Measurement("stage", stage, 8, 12, 48, 10000, 6000, 6035, 10, 120)
        actual = study.estimate(m, base, [base] * 6, mode="triple-A", slowdown=0)
        assert actual["sessions"] == 2
        assert actual["setup_s"] == 360
        assert actual["refill_s"] == (0 if stage == "A" else 140)
        if stage == "A":
            with pytest.raises(ValueError, match="session"):
                study.estimate(m, base, [base] * 3, mode="triple-A", slowdown=0.2)


def test_floor_includes_checkpoint_and_setup_time_paid_from_the_stage_budget(
    study: Any,
) -> None:
    m = study.envelope.Measurement("A-test", "A", 45, 48, 48, 10000, 100, 150, 180, 120)
    rate = study.training_cost.unit_price(48, 48)
    minimum = study.net_floor(m, 10000, 1250, 250)
    assert minimum == pytest.approx(rate * 10000 / 900)
    assert study.net_floor(m, 10000, 900, 250) > minimum
    assert study.net_floor(m, 10000, 900, 960) is None


def test_different_schedule_is_rejected_before_projection(study: Any, tmp_path: Path) -> None:
    (tmp_path / "windows.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="plan digest"):
        study.inventory(tmp_path)


@pytest.mark.parametrize("stage", ["A", "B", "C"])
@pytest.mark.parametrize("mode", ["refill", "pair-A", "triple-A", "triple-all", "6-3-3", "12-3-3"])
def test_joint_refill_choice_uses_same_session_bound_as_the_planner(
    study: Any, stage: str, mode: str
) -> None:
    base = dict(tables=10000, groups=100, cells=1000000, flops=1200000000000000)
    m = study.envelope.Measurement("example", stage, 8, 12, 48, 10000, 100, 140, 180, 120)
    count = 7
    span = 3 if mode in ("triple-all", "6-3-3", "12-3-3") else 1
    if stage == "A":
        span = {"triple-A": 3, "pair-A": 2, "6-3-3": 6, "12-3-3": 12}.get(mode, span)
    expected = ((count - 1) // span) * 40
    direct = study.envelope.price(m, count * 10000, 120, mode=mode, slowdown=0)
    actual = study.estimate(m, base, [base] * count, mode=mode, slowdown=0)
    assert actual["refill_s"] == direct["refill_s"] == expected
    assert actual["sessions"] == direct["sessions"] == 1
    assert actual["work_s"] == 700
    assert actual["price"] == pytest.approx(direct["price"])


@pytest.mark.parametrize("stage", ["B", "C"])
def test_chained_later_stages_cannot_exceed_the_session_limit(study: Any, stage: str) -> None:
    base = dict(tables=10000, groups=100, cells=1000000, flops=1200000000000000)
    m = study.envelope.Measurement("test", stage, 8, 12, 48, 10000, 6000, 6040, 10, 120)
    tim = study.estimate(m, base, [base] * 6, mode="triple-all", slowdown=0)
    assert tim["refill_s"] == 0
    assert tim["sessions"] == 2
    with pytest.raises(ValueError, match="session"):
        study.estimate(m, base, [base] * 3, mode="triple-all", slowdown=0.2)


def test_longest_a_refill_retains_billed_startups_and_cannot_cross_six_hours(study: Any) -> None:
    base = dict(tables=40000, groups=300, cells=600_000_000, flops=10**16)
    m = study.envelope.Measurement("A", "A", 51, 54, 48, 40000, 1700, 1750, 100, 250)
    result = study.estimate(m, base, [base] * 25, mode="12-3-3", slowdown=0)
    assert result["sessions"] == 3
    assert result["setup_s"] == 3 * 180
    assert result["refill_s"] == 0
    assert result["work_s"] == pytest.approx(25 * 1700, abs=1e-8)
    with pytest.raises(ValueError, match="session"):
        study.estimate(m, base, [base] * 12, mode="12-3-3", slowdown=0.1)
