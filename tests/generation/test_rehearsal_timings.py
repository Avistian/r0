"""Regression examples for duty cycles, cooldown, stop flags and memory reports."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def timing(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.timings")


def test_no_hidden_queue_wait_or_cross_stage_mfu_averaging(timing: Any) -> None:
    base = dict(
        count=1,
        model_s=1.0,
        train_s=1.0,
        input_s=0.0,
        transfer_s=0.0,
        wait_s=0.0,
        peak_gib=38.0,
        reserved_gib=40.0,
        rows=50,
        width=20,
    )
    slow = dict(
        base,
        count=20,
        model_s=9.0,
        train_s=50.0,
        input_s=0.9,
        transfer_s=0.1,
        wait_s=1.0,
        peak_gib=39.0,
    )
    row = timing.utilization([base, slow], timing.demand.PEAK, 100.0)
    assert row["active_mfu"] == pytest.approx(1 / 11)
    assert row["compute_mfu"] == pytest.approx(1 / 10)
    assert row["worker_mfu"] == pytest.approx(1 / 100)
    assert row["active_s"] == pytest.approx(11)
    assert row["input_over_100ms"] == 1
    assert row["wait_fraction"] == pytest.approx(1 / 11)
    assert row["max_allocated_gib"] == 39
    assert row["max_batch"] == 20
    assert row["worker_tps"] == pytest.approx(0.21)
    assert not row["no_queue_stalls"]
    assert row["safe_memory"]
    assert not row["reached_fill_band"]


def test_reject_aggregate_with_impossible_elapsed_time(timing: Any) -> None:
    sample = dict(
        count=20,
        model_s=3.0,
        train_s=8.0,
        input_s=1.0,
        transfer_s=0.0,
        wait_s=1.0,
        peak_gib=34.0,
        reserved_gib=50.0,
        rows=120,
        width=64,
    )
    with pytest.raises(ValueError, match="elapsed"):
        timing.utilization([sample], 1.0, 5.0)


def test_refusals_cost_worker_time_and_extras_do_not_count(timing: Any) -> None:
    service = timing.Service()
    service.add(dict(section="attempt", group="typed", status="accepted", cpu=1.0, wall=1.1))
    service.add(
        dict(section="attempt", group="typed", status="refused", cpu=2.0, wall=2.2, reason="oob")
    )
    service.add(dict(section="extra-attempt", group="typed", status="accepted", cpu=3.0, wall=3.1))
    stats = service.stats()
    assert stats["cpu_s"] == pytest.approx(3.0)
    assert stats["wasted_cpu_s"] == pytest.approx(3.0)
    assert stats["refused_cpu_s"] == pytest.approx(2.0)
    assert stats["accepted"] == 1
    assert stats["refused"] == 1
    assert stats["speculative"] == 1
    assert stats["reasons"] == {"oob": 1}


def test_group_numerical_refusals_without_dropping_their_cost(timing: Any) -> None:
    service = timing.Service()
    for part in ("0..197", "0..198", "4096..8192"):
        service.add(
            dict(
                section="attempt",
                group="typed",
                status="refused",
                reason="nonfinite graph rows " + part,
                cpu=0.25,
                wall=0.3,
            )
        )
    service.add(
        dict(
            section="attempt",
            group="equal",
            status="refused",
            reason="nonfinite graph component",
            cpu=0.2,
            wall=0.25,
        )
    )
    result = service.stats()
    assert result["reasons"] == {"nonfinite graph rows": 3, "nonfinite graph component": 1}
    assert result["reason_cpu"]["nonfinite graph rows"] == pytest.approx(0.75)
    assert sum(result["reason_cpu"].values()) == pytest.approx(result["refused_cpu_s"])
