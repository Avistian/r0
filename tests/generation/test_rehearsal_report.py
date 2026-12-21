"""Distinguish a measured diagnostic from permission to scale."""

import sys
from hashlib import sha256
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


def reference_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    points: list[dict[str, Any]] = []
    rankings: list[dict[str, Any]] = []
    for stage, cursor, total in import_module("rehearsal.curve").points():
        identity = dict(
            stage=stage, tables=total, snapshot_sha256=sha256(str(total).encode()).hexdigest()
        )
        points.append(dict(**identity, stage_tables=cursor, context_cap=4096, relative_loss=0.25))
        rankings.append(dict(**identity, binary_auc=0.86, multiclass_auc=0.94))
    return points, rankings


def test_on_track_reference_counts_only_observed_points(report: Any) -> None:
    points, rankings = reference_rows()
    combined = report.reference(points, rankings)
    assert len(combined) == 36
    assert combined[0]["stage_fraction"] == 0
    assert [r["tables"] for r in combined if r["stage_fraction"] == 1] == [
        981200,
        997600,
        1000000,
    ]
    b = next(r for r in combined if r["stage"] == "B")
    assert b["stage_fraction"] == pytest.approx(2400 / 16400)
    assert b["tables"] == 983600
    assert b["stage_target"] == 16400
    assert b["binary_auc"] == 0.86
    assert b["multiclass_auc"] == 0.94
    assert b["relative_loss"] == 0.25
    assert b["context_cap"] == 4096
    assert b["panel_sha256"] == report.review_rules.PANELS["A"]


def test_on_track_reference_rejects_missing_or_mismatched_results(report: Any) -> None:
    points, rankings = reference_rows()
    with pytest.raises(ValueError, match="reference"):
        report.reference(points[:-1], rankings[:-1])
    with pytest.raises(ValueError, match="reference"):
        report.reference(points, rankings[:-1])
    for key, value in (("stage", "A"), ("context_cap", 60000), ("snapshot_sha256", "wrong")):
        wrong = [*points[:-1], {**points[-1], key: value}]
        with pytest.raises(ValueError, match="reference"):
            report.reference(wrong, rankings)
