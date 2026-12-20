"""Preserve original 50M window boundaries and quotas in later stage CPU checks."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.later")


def test_costly_chain_respects_the_original_partition_and_includes_a_partial_tail(
    study: Any,
) -> None:
    trial = dict(tables=1200, groups=100, cells=12000, flops=12000)
    rows = [dict(trial, groups=g) for g in [50, 100, 150, 175, 100, 100, 200]]
    rows[-1]["tables"] = 400
    assert study.identify(rows, trial, "initial") == rows[:3]
    assert study.identify(rows, trial, "heavy") == rows[3:6]
    assert study.identify(rows, trial, "tail") == rows[-1:]
    with pytest.raises(ValueError, match="chain selection"):
        study.identify(rows, trial, "best")


@pytest.mark.parametrize(
    ("stage", "first", "count", "start_seed", "workers"),
    [("B", 49057200, 7200, 3671228, 16), ("C", 49879600, 3600, 3671571, 12)],
)
def test_preparing_three_windows_keeps_each_shape_seed_and_proposal_range(
    study: Any, stage: str, first: int, count: int, start_seed: int, workers: int
) -> None:
    layout = study.Layout((49_057_200, 822_400, 120_400), 3670001)
    records: list[dict[str, Any]] = []
    for i in range(3):
        w = layout.at(first + i * count // 3)
        records.append(study.curriculum.measure(w, recipe="C128M6"))
    cases = study.series(records, stage, 3)
    assert cases.total == count
    assert [c.workers for c in cases.cases] == [3, 3, 3]
    assert [c.seed for c in cases.cases] == list(range(start_seed, start_seed + 3))
    assert all(c.stage == stage and c.pages == 16 and c.recipe == "C" for c in cases.cases)
    assert all(r["workers"] == workers for r in records)
    for c in cases.cases:
        assert all(c.role(i)[0] != "equal" for i in range(c.count))
    with pytest.raises(ValueError, match="worker count"):
        study.series(records, stage, workers + 1)
    records[0]["shape_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="shape"):
        study.series(records, stage, 3)


def test_short_stage_cannot_stand_in_for_long_windows(study: Any) -> None:
    with pytest.raises(ValueError, match="later stage"):
        study.series([], "A", 3)
