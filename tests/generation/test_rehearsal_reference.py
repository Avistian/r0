"""Only emit verified aggregate reference points in the course data."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    return import_module("reference_export")


def test_curve_records_expose_only_clocks_metrics_and_weight_fingerprint(reference: Any) -> None:
    raw = {k: "0.42424242818" for k in reference.METRICS}
    raw.update(
        tables="1100",
        stage="A",
        stage_tables="1100",
        updates="100",
        stage_updates="100",
        panel_sha256=reference.PANEL,
        weights_sha256="b" * 64,
        context_cap="4096",
        datasets="48",
        splits="2",
        queries="128",
        private_path="/local-only",
        regression_r2="-0.22",
    )
    saved = reference.compact(raw)
    assert saved["tables"] == 1100
    assert saved["stage"] == "A"
    assert saved["weights_sha256"] == "b" * 64
    assert saved["binary_auc"] == "0.42424243"
    assert saved["regression_r2"] == "-0.22000000"
    assert "private_path" not in saved
    for k, v in (
        ("relative_loss", "nan"),
        ("stage", "R"),
        ("stage_tables", "1101"),
        ("updates", "0"),
        ("context_cap", "10000"),
        ("datasets", "47"),
        ("queries", "256"),
        ("weights_sha256", "invalid"),
        ("panel_sha256", "f" * 64),
        ("binary_auc", "1.1"),
        ("regression_r2", "1.01"),
        ("binary_log_loss", "-0.1"),
        ("multiclass_relative_loss", "0.2"),
    ):
        with pytest.raises(ValueError, match="invalid development observation"):
            reference.compact({**raw, k: v})


def test_stage_totals_reset_at_the_matching_exit(reference: Any) -> None:
    def update(n: int, stage: str, k: int, steps: int, tick: int) -> dict[str, Any]:
        return dict(tables=n, stage=stage, stage_tables=k, updates=steps, stage_updates=tick)

    a = update(0, "A", 0, 0, 0)
    b = update(900000, "A", 900000, 100, 100)
    c = update(970000, "B", 70000, 500, 400)
    d = update(1000000, "C", 30000, 650, 150)
    reference.check_clocks("rising", [a, b, c, d])
    with pytest.raises(ValueError, match="wrong stage exit"):
        reference.check_clocks("control", [a, b, c, d])
    for change in (
        dict(stage="A"),
        dict(stage_tables=69000),
        dict(stage_updates=500),
        dict(updates=10),
    ):
        with pytest.raises(
            ValueError, match="wrong stage exit|inconsistent table and update clocks"
        ):
            reference.check_clocks("rising", [a, b, {**c, **change}, d])
