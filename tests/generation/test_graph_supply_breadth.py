"""Separate changes in source/width frequencies from within-band prevalence."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.breadth")


def test_standardize_at_the_frozen_frequencies_even_when_fresh_group_sizes_change(
    audit: Any,
) -> None:
    item = audit.Table
    frozen = [item("native", 2, 4, 3)] * 3 + [item("history", 0, 65, 0)]
    proposed = [item("native", 2, 3, 0), item("history", 0, 120, 10), item("history", 0, 200, 1)]
    records, cells = audit.profile(frozen, proposed)
    summary = {r["population"]: r for r in records if r["section"] == "all"}
    old = summary["frozen"]
    new = summary["proposed"]
    assert old["tables"] == 4
    assert old["categorical"] == 3
    assert old["narrow"] == 3
    assert old["wide"] == 1
    assert new["categorical"] == 2
    assert new["columns"] == 323
    assert new["categorical_columns"] == 11
    assert sum(r["standardized_count"] for r in cells) == 1.0
    assert sum(r["reference"] for r in cells) == 4


def test_a_missing_control_band_cannot_silently_acquire_zero_probability(audit: Any) -> None:
    a = audit.Table("fresh", 2, 24, 4)
    for wrong in (audit.Table("fresh", 2, 25, 4), audit.Table("history", 2, 24, 4)):
        with pytest.raises(ValueError, match="missing proposed"):
            audit.profile([a], [wrong])
    with pytest.raises(ValueError, match="categorical"):
        audit.Table("native", 2, 2, 3)
