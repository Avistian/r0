"""A matched learning curve cannot be assembled from unbound or reversed points."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def history(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.history")


def test_curve_cannot_skip_a_window_or_reset_step_count_early(history: Any) -> None:
    points = [
        dict(stage="A", stage_tables=0, tables=0, stage_updates=0),
        dict(stage="A", stage_tables=10000, tables=10000, stage_updates=65),
        dict(stage="A", stage_tables=50000, tables=50000, stage_updates=337),
    ]
    assert [r["updates"] for r in history.chronology(points)] == [0, 65, 337]
    with pytest.raises(ValueError, match="window"):
        history.chronology(points[::2])
    points[-1]["stage_updates"] = 64
    with pytest.raises(ValueError, match="clock"):
        history.chronology(points)


def test_later_stages_inherit_global_table_and_step_counts(history: Any) -> None:
    points = [
        dict(stage=s, stage_tables=c, tables=n, stage_updates=c // 100)
        for s, c, n in history.curve.points()
    ]
    rows = history.chronology(points)
    assert rows[-1]["updates"] == 10000
    assert rows[-1]["stage_updates"] == 24
    assert rows[-1]["tables"] == 1000000
    assert len(rows) == 36


def test_regression_statistics_cover_only_observed_batches(history: Any) -> None:
    base = dict(section="update", classification=False, loss=0.25, count=4, cursor=4, grad_norm=0.1)
    rows = [
        base,
        dict(base, classification=True, cursor=8),
        dict(
            base,
            cursor=12,
            loss=3.0,
            query_stats=dict(
                max_abs_z=4800, zero_pinball=3.1, over_10=2, over_1k=1, scale=0.04, max_address=3
            ),
        ),
    ]
    out = history.tails(rows)
    assert out["regression"] == 8
    assert out["measured"] == 4
    assert out["over_1k"] == 1
    assert out["max_abs_z"] == 4800
    assert out["loss_at_max"] == 3.0
    assert out["zero_at_max"] == 3.1
    assert history.tails([base])["max_abs_z"] is None
    with pytest.raises(ValueError, match="tail"):
        history.tails([dict(rows[-1], classification=True)])


def test_rates_follow_tables_including_uneven_accumulations(history: Any) -> None:
    base = dict(count=1, lr=0.1, loss=0.5, window=1, stepped=False, grad_norm=None)
    identity = dict(peak=0.0008, plan=dict(inventory_heads=[200, 400], steps=100))
    step = dict(base, lr=0.0008, window=2, stepped=True, grad_norm=1.0, optimizer_step=1)
    final = dict(step, count=198, window=198, lr=1e-7, optimizer_step=2)
    result = history.dynamics.segment([base, step, final], identity, True, 0)
    assert result["tables"] == 200
    assert result["batches"] == 3
    assert result["steps"] == 2
    assert result["end_lr"] == pytest.approx(1e-7)
    with pytest.raises(ValueError, match="learning rate"):
        history.dynamics.segment([base, step, dict(final, lr=0.0008)], identity, True, 0)
    with pytest.raises(ValueError, match="accumulation"):
        history.dynamics.segment([base], identity, True, 0)
    with pytest.raises(ValueError, match="accumulation"):
        history.dynamics.segment([base, dict(step, window=1)], identity, True, 0)


def test_separate_robust_loss_and_unhidden_peak(history: Any) -> None:
    identity = dict(peak=0.0008, plan=dict(inventory_heads=[5, 6], steps=3))
    rows = [
        dict(
            count=2,
            classification=False,
            lr=rate,
            loss=loss,
            grad_norm=0.3,
            stepped=True,
            window=2,
            optimizer_step=i + 1,
            loss_spike=loss > 1,
        )
        for i, (rate, loss) in enumerate([(0.0008, 0.1), (0.00040005, 2e17), (1e-7, 0.11)])
    ]
    result = history.dynamics.segment(rows, identity, False, 0)
    assert result["median_loss"] == pytest.approx(0.11)
    assert result["max_loss"] == pytest.approx(2e17)
    assert result["loss_spikes"] == 1
