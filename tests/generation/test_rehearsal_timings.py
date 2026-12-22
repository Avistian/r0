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


def test_shape_distributions_count_tables_but_charge_model_time_once(timing: Any) -> None:
    small = dict(count=250, rows=512, width=16, model_s=0.25)
    medium = dict(count=2, rows=25000, width=256, model_s=0.75)
    large = dict(count=1, rows=60000, width=512, model_s=2.0)
    stats, bins = timing.sizes.summarize("C", [small, medium, large])
    assert stats["tables"] == 253
    assert stats["median_rows"] == 512
    assert stats["median_width"] == 16
    assert stats["rows"] == 238000
    assert stats["cells"] == 250 * 512 * 16 + 50000 * 256 + 60000 * 512
    assert stats["over_25000"] == stats["over_50000"] == 1
    assert stats["at_cap"] == 1
    assert stats["long_wide"] == 3
    assert sum(b["tables"] for b in bins) == stats["tables"]
    assert sum(b["cells"] for b in bins) == stats["cells"]
    assert sum(b["model_s"] for b in bins) == 3
    assert {b["row_high"] for b in bins if b["tables"]} == {512, 25000, 60000}
    assert [b["tables"] for b in bins if b["width_low"] == 256 and b["tables"]] == [2, 1]


def test_shape_bounds_distinguish_qualification_from_joint_exposure(timing: Any) -> None:
    first = dict(count=1, rows=4096, width=3, model_s=0.5)
    second = dict(count=1, rows=512, width=512, model_s=0.1)
    summary, _ = timing.sizes.summarize("A", [first, second])
    assert summary["at_cap"] == 0
    assert summary["median_rows"] == (512 + 4096) / 2
    assert summary["median_width"] == (3 + 512) / 2
    assert summary["width_512"] == 1
    for bad in (dict(rows=4097), dict(width=513), dict(count=0), dict(model_s=float("nan"))):
        with pytest.raises(ValueError, match="shape"):
            timing.sizes.summarize("A", [dict(first, **bad)])
