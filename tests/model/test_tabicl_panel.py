"""Oracles, balance and fail-closed checks for a standalone diagnostic panel."""

import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
panel = import_module("mixture367.tabicl_panel")


def test_panel_is_crossed_balanced_and_reproducible() -> None:
    keys = panel.schedule()
    assert len(keys) == 192
    assert len(set(keys)) == len(keys)
    assert Counter(t for t, _, _ in keys) == dict.fromkeys(panel.TASKS, 64)
    assert Counter(f for _, f, _ in keys) == dict.fromkeys(panel.FAMILIES, 24)
    for task, family, draw in keys:
        v, y = panel.example(task, family, draw)
        assert v.task_type == task
        assert v.context_count == 512
        assert len(y) == 128
        assert len(v.features) == (72 if family == "wide" else 8)
        if v.classes:
            assert set(v.context_targets) == set(v.classes)
            assert set(y) <= set(v.classes)
        if draw == 0:
            assert panel.example(task, family, draw) == (v, y)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_known_category_lookups_and_shift(task: str) -> None:
    for family, n in (("lookup-8", 8), ("lookup-320", 320), ("unseen", 8), ("missing", 8)):
        v, y = panel.example(task, family, 1)
        (j,) = [k for k, f in enumerate(v.features) if f.kind == "categorical"]
        levels = {r.values[j] for r in v.context}
        assert len(levels - {None}) == n
        assert (None in levels) == (family == "missing")
        unseen = sum(r.values[j] not in levels for r in v.queries)
        assert unseen == (32 if family == "unseen" else 0)
        if family.startswith("lookup"):
            # This independent oracle only reads the designated column and support labels.
            mapping = {r.values[j]: t for r, t in zip(v.context, v.context_targets, strict=True)}
            assert tuple(mapping[r.values[j]] for r in v.queries) == y


def test_symmetric_skill_limits_leverage_and_checks_coverage() -> None:
    assert panel.relative_skill(0.0, 0.0) == 0.0
    assert panel.relative_skill(1.0, 0.0) == -1.0
    assert panel.relative_skill(0.0, 1.0) == 1.0
    assert panel.relative_skill(1e-20, 2e-20) == pytest.approx(1 / 3)
    assert panel.relative_skill(1e308, 1e308) == 0.0
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            panel.relative_skill(bad, 1.0)
    records: list[dict[str, Any]] = [
        dict(task=t, family=f, draw=i, loss=0.25, constant=0.5, shuffled=1.0)
        for t, f, i in panel.schedule()
    ]
    report = panel.summarize(records)
    assert report["macro"] == pytest.approx(1 / 3)
    records[-1]["loss"] = 1e30
    changed = panel.summarize(records)
    assert abs(changed["macro"] - report["macro"]) <= 2 / 192
    assert changed["macro"] == pytest.approx(
        fmean((0.5 - float(r["loss"])) / (0.5 + float(r["loss"])) for r in records)
    )
    for bad_rows in (records[:-1], [records[1], *records[1:]], records[::-1]):
        with pytest.raises(ValueError, match="exactly once"):
            panel.summarize(bad_rows)
