"""Distinguish a measured diagnostic from permission to scale."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.report")


def test_clean_vram_is_separate_from_fill_and_throughput(report: Any) -> None:
    h = dict(wait_fraction=0.05, queue_s=0.01, active_mfu=0.045, max_allocated_gib=44.0)
    assert report.failures(h) == ["queue_stall", "wait", "mfu", "underfill"]
    h.update(wait_fraction=0.0499, queue_s=0, active_mfu=0.3, max_allocated_gib=72.0)
    assert not report.failures(h)
    h.update(max_allocated_gib=73.0)
    assert report.failures(h) == ["peak"]
    h.update(active_mfu=float("nan"))
    with pytest.raises(ValueError, match="invalid"):
        report.failures(h)


def test_partial_history_cannot_be_a_baseline(report: Any) -> None:
    checks = dict(queue_s=0, wait_fraction=0.001, active_mfu=0.31, max_allocated_gib=68.0)
    results = [dict(stage=s, hardware=checks) for s in "ABC"]
    assert report.decision(results, complete=True)["production"] == "UNQUALIFIED"
    assert report.decision(results[:1], complete=False)["curve"] == "PARTIAL"
    with pytest.raises(ValueError, match="incomplete"):
        report.decision(results[:2], complete=True)
    results[1]["hardware"] = dict(checks, wait_fraction=0.1)
    assert report.decision(results, complete=True)["production"] == "HOLD"
    assert report.decision(results, complete=True)["failures"]["B"] == ["wait"]
