"""Audit per-family admission from the entire workload as well as tiny census slots."""

import sys
from importlib import import_module

import pytest


def test_family_table_credits_only_rows_in_consumed_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    supply = import_module("graph_supply_audit.families")
    case: dict[str, object] = dict(
        section="attempt",
        group="equal",
        rows=4096,
        trial="4096-mfu50",
        worker_wall=4.0,
        raw_s=2.0,
        active=511,
        peak_kib=5566,
        family="analytic/rff",
        classes=2,
    )
    events: list[dict[str, object]] = [
        case | dict(status="refused", slot=1, reason="unpredictable", address=10),
        case | dict(status="accepted", slot=1, address=11),
        case | dict(status="accepted", slot=2, address=12),
        dict(section="batch", slots=[1], trial="4096-mfu50"),
        dict(section="unused", slot=2, trial="4096-mfu50", address=12),
    ]
    [row] = supply.summarize(events)
    assert (row["attempts"], row["generated"], row["admitted"], row["delivered"]) == (3, 3, 2, 1)
    assert row["cpu_wall_per_delivered_s"] == 12
    assert row["median_raw_s"] == 2
    assert row["median_active"] == 511
    assert row["all_active"] == 0
    events[2]["rows"] = 60000
    with pytest.raises(ValueError, match="Equal"):
        supply.summarize(events)
