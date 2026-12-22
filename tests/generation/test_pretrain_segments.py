"""Separate a gross reservation from a point estimate, including the first 10k."""

import sys
from decimal import Decimal
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def segments(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("pretrain.segments")


def windows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    first = 0
    for s, n in [("A", 10000), ("A", 40000), ("A", 40000), ("B", 2400), ("C", 1200)]:
        rows.append(
            dict(
                index=len(rows), stage=s, tables=n, first=first, flops=1e15, exact=0, exact_flops=0
            )
        )
        first += n
    return rows


def test_segments_obey_the_pilot_bound_and_reset_only_the_stage_clock(segments: Any) -> None:
    data = windows()
    plan = list(segments.partition(data))
    assert [(r["stage"], r["cursor"], r["windows"]) for r in plan] == [
        ("A", 0, 1),
        ("A", 10000, 2),
        ("B", 0, 1),
        ("C", 0, 1),
    ]
    assert [r["first"] for r in plan] == [0, 10000, 90000, 92400]
    assert sum(r["tables"] for r in plan) == 93600
    assert Decimal(plan[0]["maximum_usd"]) < 2
    for r in plan:
        assert Decimal(r["maximum_usd"]) == segments.budget.maximum(64, r["timeout"])
        assert r["timeout"] >= r["active_s"] / 0.85 + r["overhead_s"] + segments.EXTRA
        assert r["timeout"] <= 12000


def test_stage_chains_must_fit_the_worker_lifetime(segments: Any) -> None:
    data = windows()
    data[2]["flops"] = 1e24
    with pytest.raises(ValueError, match="lifetime"):
        list(segments.partition(data))


def test_prevent_crossing_a_hole_or_merging_the_pilot(segments: Any) -> None:
    data = windows()
    data[1]["first"] += 200
    with pytest.raises(ValueError, match="nonconsecutive"):
        list(segments.partition(data))
    with pytest.raises(ValueError, match="pilot"):
        list(segments.partition(windows()[1:]))
