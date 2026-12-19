"""Price a fixed inventory with explicit inter-window costs and CPU limits."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.envelope")


def sample(study: Any, **kw: Any) -> Any:
    values = dict(
        phase="test",
        stage="A",
        workers=61,
        cores=64,
        memory_gib=64,
        tables=40_000,
        seconds=320.0,
        packet_s=380.0,
        ceiling=131.0,
        gflops=200.0,
    )
    values.update(kw)
    return study.Measurement(**values)


def test_service_time_charges_hidden_cpu_work_and_both_utilization_targets(study: Any) -> None:
    m = sample(study)
    need = study.demand_row(m, 200.0, 0.3)
    assert need["tables_s"] == pytest.approx(468.0)
    assert need["min_workers"] == 208
    assert need["wait_floor_pct"] == pytest.approx(100 * (1 - 131 / 468))
    assert not need["capacity_possible"]
    assert study.demand_row(m, 200.0, 0.5)["min_workers"] == 346
    assert study.demand_row(m, 1000.0, 0.3)["capacity_possible"]
    assert not study.demand_row(replace(m, ceiling=0.95 * 468), 200.0, 0.3)["capacity_possible"]


def test_price_charges_measured_gaps_partial_windows_and_180s_startup(study: Any) -> None:
    m = sample(study)
    # First 40k cost 320s. Second is half-size, still pays a complete refill.
    steady = study.price(m, 60000, 200, mode="steady", slowdown=0.0)
    refill = study.price(m, 60000, 200, mode="refill", slowdown=0.0)
    assert steady["work_s"] == pytest.approx(480)
    assert steady["windows"] == 2
    assert steady["hours"] == pytest.approx(660 / 3600)
    assert refill["hours"] == pytest.approx(720 / 3600)
    assert refill["setup_s"] == pytest.approx(180)
    assert refill["refill_s"] == pytest.approx(60)
    assert refill["price"] == pytest.approx(720 * 0.00172748 / 0.9)
    assert study.price(m, 60000, 220, mode="refill", slowdown=0.1)["work_s"] == pytest.approx(580.8)
    assert study.price(m, 60000, 20, mode="steady", slowdown=0.0)["work_s"] == pytest.approx(480)


def test_six_hour_sessions_never_split_windows_or_give_extra_throughput(study: Any) -> None:
    m = sample(study)
    # 66 full updates fit before the six-hour cutoff. The 67th would overrun.
    out = study.price(m, 67 * 40000, 200, mode="steady", slowdown=0.0)
    assert out["sessions"] == 2
    assert out["setup_s"] == 360
    assert out["hours"] == pytest.approx((67 * 320 + 360) / 3600)
    assert study.price(replace(m, ceiling=100.0), 40000, 200, mode="steady", slowdown=0.0)[
        "work_s"
    ] == pytest.approx(400)
    with pytest.raises(ValueError, match="session"):
        study.price(replace(m, ceiling=0.01), 40000, 200, mode="steady", slowdown=0.0)


@pytest.mark.parametrize("recipe", ["C128", ""])
def test_a_changed_or_unidentified_height_law_cannot_reuse_measured_cost(
    study: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipe: str
) -> None:
    def measured(_root: Path) -> list[Any]:
        return [sample(study, phase="contextA")]

    monkeypatch.setattr(study, "load", measured)
    schedule = tmp_path / "schedule.csv"
    schedule.write_text(
        "stage,tables,windows,flops" + (",recipe" if recipe else "") + "\n"
        "A,49057200,1227,10823020551059438208" + ("," + recipe if recipe else "") + "\n"
        "B,822400,343,4957120023721514496\n"
        "C,120400,101,2901497620654392960\n"
    )
    out = tmp_path / "price"
    with pytest.raises(ValueError, match="unmeasured height recipe"):
        study.build(tmp_path, schedule, out)
    assert not out.exists()


def test_a_short_probe_rates_the_longer_window_at_its_sustained_speed_only(study: Any) -> None:
    trial = study.Measurement("linked", "A", 53, 56, 48, 12000, 100, 165, 110, 240)
    a = study.price(trial, 80000, 220, mode="refill", slowdown=0.0, span=40000)
    assert a["windows"] == 2
    assert a["work_s"] == pytest.approx(80000 / 110)
    assert a["refill_s"] == 65
    short = study.price(trial, 80000, 220, mode="refill", slowdown=0.0)
    assert short["work_s"] == pytest.approx(a["work_s"])
    assert short["refill_s"] == 390
    with pytest.raises(ValueError, match="invalid training window"):
        study.price(trial, 80000, 220, mode="refill", slowdown=0.0, span=40001)


@pytest.mark.parametrize(("mode", "gaps"), [("pair-A", 2), ("triple-A", 1)])
def test_amortize_refill_in_stage_a_only_and_charge_final_short_window(
    study: Any, mode: str, gaps: int
) -> None:
    m = sample(study)
    plan = study.price(m, 180000, 200, mode=mode, slowdown=0.0)
    assert plan["windows"] == 5
    assert plan["refill_s"] == gaps * 60
    assert plan["work_s"] == 1440
    b = replace(m, stage="B")
    assert study.price(b, 180000, 200, mode=mode, slowdown=0.0)["refill_s"] == 240
    # A full pair takes 640 s. Session one can contain 30 such pairs,
    # leaving room for an unpaired final window only if it is the last one.
    if mode == "pair-A":
        p = study.price(m, 62 * 40000, 200, mode=mode, slowdown=0.0)
        assert p["sessions"] == 2
        assert p["refill_s"] == 29 * 60


def test_price_requires_the_measured_worker_count(
    study: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def measured(_root: Path) -> list[Any]:
        return [sample(study, phase="contextA")]

    monkeypatch.setattr(study, "load", measured)
    schedule = tmp_path / "schedule.csv"
    schedule.write_text(
        "stage,tables,windows,flops,recipe,workers\n"
        "A,49057200,1227,10823020551059438208,C1024,53\n"
        "B,822400,343,4957120023721514496,C,16\n"
        "C,120400,101,2901497620654392960,C,12\n"
    )
    out = tmp_path / "prices"
    with pytest.raises(ValueError, match="worker count"):
        study.build(tmp_path, schedule, out)
    assert not out.exists()


@pytest.mark.parametrize("mode", ["steady", "refill", "pair-A", "triple-A"])
def test_minimum_rate_includes_final_short_window_and_session_start(study: Any, mode: str) -> None:
    measured = sample(study, seconds=326, packet_s=377, ceiling=280)
    count = 49_057_200
    target = 102.5

    def independent(rate: float) -> float:
        # Count session openings without running the scheduler.
        span = 40_000 * {"pair-A": 2, "triple-A": 3}.get(mode, 1)
        seconds = span / rate
        gap = 0 if mode == "steady" else 51
        size = int((21600 - 180 + gap) // (seconds + gap))
        groups, tail = divmod(count, span)
        full, extra = divmod(groups, size)
        assert tail > 0
        take_tail = extra * (seconds + gap) + tail / rate <= 21600 - 180
        sessions = full + 1 + int(not take_tail)
        paid = count / rate + sessions * 180 + (groups + 1 - sessions) * gap
        return paid * (0.000747 + 64 * 0.0000131 + 64 * 0.00000222) / 0.9

    available = independent(target)
    result = study.minimum_rate(measured, count, available, mode=mode, span=40_000)
    assert result == pytest.approx(target, rel=1e-8)
    assert independent(result * 0.99999) > available
    assert independent(result * 1.00001) < available
    with pytest.raises(ValueError, match="available"):
        study.minimum_rate(measured, count, float("nan"), mode=mode, span=40_000)
