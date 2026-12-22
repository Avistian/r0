"""An offline main plan must survive the same replay gate used by training."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def inventory(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("pretrain.inventory")


def test_first_window_is_replayable_and_counts_are_table_weighted(inventory: Any) -> None:
    layout = inventory.plan.select(45_000_000)
    w = layout.at(0)
    report = inventory.measure(layout, w)
    assert report["tables"] == 10000
    assert report["equal"] == 650
    assert report["classification"] == 6667
    assert report["regression"] == 3333
    assert report["exact"] == 0
    assert report["over_4096"] == 0
    assert report["batches"] > 1
    assert report["flops"] > 0
    case = layout.case(w)
    groups = case.series()
    assert report["cells"] == sum(g.rows * g.width * len(g.slots) for g in groups)
    assert report["shape_sha256"] == w.identity(groups, **inventory.plan.POLICY)
    assert report["max_batch"] <= 160
    assert report["predicted_peak_gib"] <= 72
    # A worker rechecks its actual shapes against this digest before use.
    marks = ["0" * 64 for window in layout.windows() if window.stage == "A"]
    marks[0] = report["shape_sha256"]
    series = import_module("graph_supply.relay").Series((case,))
    verified = import_module("graph_supply.session_inventory").Inventory(
        inventory.stage_rows(layout, "A", marks)
    )
    verified.require_stage(layout)
    verified.verify(0, series)
    marks[0] = "b" * 64
    changed = import_module("graph_supply.session_inventory").Inventory(
        inventory.stage_rows(layout, "A", marks)
    )
    changed.require_stage(layout)
    with pytest.raises(ValueError, match="wrong window"):
        changed.verify(0, series)
