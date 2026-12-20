"""The long-stage timing audit never invents admission or training events."""

import csv
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def estimate(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.later_wait")


def test_later_service_cost_cannot_be_less_than_observed(estimate: Any) -> None:
    control = dict(tables=1200, proposal_wall_s=1800)
    assert estimate.minimum_factor(control, 1000, 1200) == pytest.approx(1.8)
    assert estimate.minimum_factor(control, 6000, 3600) == 1
    with pytest.raises(ValueError, match="invalid service"):
        estimate.minimum_factor(control, float("nan"), 1200)


def test_refused_proposals_are_charged_once_for_each_repeat_of_an_address_index(
    estimate: Any,
) -> None:
    cases = [estimate.pool.configuration(name) for name in ("long25", "long60")]
    original = [
        dict(status="refused", slot=2, attempt=0, reason="unpredictable", wall=2),
        dict(status="accepted", slot=2, attempt=1, wall=4),
    ]
    for case in cases:
        rows = [dict(r, group=case.role(2)[0], family="graph_scm") for r in original]
        req = estimate.proposals(rows, case, expected={2})
        assert list(req[2]) == [0, 1]
        assert sum(r["wall"] for r in req[2].values()) == 6
        with pytest.raises(ValueError, match="incomplete"):
            estimate.proposals(rows[:1], case, expected={2})
        with pytest.raises(ValueError, match="invalid long"):
            estimate.proposals(rows + rows, case, expected={2})
        with pytest.raises(ValueError, match="invalid long"):
            estimate.proposals([rows[0], dict(rows[1], origin=5)], case, expected={2})
        with pytest.raises(ValueError, match="invalid long"):
            estimate.proposals([rows[0], dict(rows[1], group="equal")], case, expected={2})


def test_a_buffer_can_hide_a_failure_of_mean_supply(estimate: Any) -> None:
    assert estimate.bound(2, 1) == pytest.approx(2.98)
    assert estimate.bound(0, 5) > 5
    with pytest.raises(ValueError, match="invalid wait"):
        estimate.bound(0, -1)


def test_joint_worker_search_uses_all_traces_and_a_strict_limit(estimate: Any) -> None:
    records = [
        dict(workload=scope, workers=n, wait_pct=v, floor_pct=0)
        for scope, values in (
            ("measured", (1, 2, 2)),
            ("initial", (6, 4.2, 1.5)),
            ("heavy", (4, 3.8, 1.0)),
        )
        for n, v in zip((16, 20, 24), values, strict=True)
    ]
    result = estimate.sizes(records)
    assert [r["viable"] for r in result] == [False, False, True]
    assert result[1]["worst_trace"] == "initial"
    assert result[2]["cores"] == 28
    with pytest.raises(ValueError, match="missing workload"):
        estimate.sizes(records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        estimate.sizes(records + records[:1])


def test_unsatisfied_capacity_stays_visible_when_no_worker_count_fits(estimate: Any) -> None:
    rows: list[dict[str, float]] = [
        dict(viable=False, workers=16, bound_pct=9),
        dict(viable=False, workers=20, bound_pct=8),
    ]
    assert estimate.preferred(rows) == rows[1]
    assert estimate.preferred(rows)["viable"] is False
    rows.extend(
        [dict(viable=True, workers=24, bound_pct=4.9), dict(viable=True, workers=28, bound_pct=1.1)]
    )
    assert estimate.preferred(list(reversed(rows))) == rows[2]
    with pytest.raises(ValueError, match="empty comparison"):
        estimate.preferred([])


def test_long_replay_clocks_survive_the_buffer_sweep(
    estimate: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = replace(estimate.pool.configuration("long25"), count=200)
    groups = case.series()
    calls = {i: {0: dict(wall=0.1)} for i in range(case.count)}
    trial = estimate.queue_model.Trace(
        "long25", case, groups, calls, [1.0] * len(groups), dict(cold_s=1, wait_fraction=0.002)
    )
    actual = dict(
        stage="B", phase="long25", workers=60, tables=case.count, proposal_wall_s=20, mfu_pct=16
    )
    monkeypatch.setattr(estimate, "reference", Mock(return_value=(actual, [trial])))
    monkeypatch.setattr(estimate, "local", Mock(return_value=[trial]))
    path = tmp_path / "supply.jsonl.gz"
    path.write_bytes(b"test")
    out = tmp_path / "results"
    estimate.run(tmp_path, tmp_path, out, path, "long25", 3, tmp_path, tmp_path, tmp_path)

    def contents(name: str) -> list[dict[str, str]]:
        with (out / f"long-{name}.csv").open() as f:
            return list(csv.DictReader(f))

    clocks = contents("wait")
    assert len(clocks) == 1 + 4 * 3 * 2
    assert clocks[0]["workload"] == "original"
    assert clocks[0]["actual_wait_pct"] == "0.2"
    assert all(r["actual_wait_pct"] == "" for r in clocks[1:])
    assert {r["workload"] for r in clocks[1:]} == {"initial", "heavy", "tail", "measured"}
    assert {int(r["pages"]) for r in contents("sizing")} == {16}
    sizes = {16, 24, 32, 48, 64, 96, 128}
    assert {int(r["pages"]) for r in contents("buffer")} == sizes
    for choice in contents("buffer"):
        supported = int(choice["pages"]) <= 64
        assert choice["supported"] == str(supported)
        passed = float(choice["bound_pct"]) < 5
        assert choice["wait_pass"] == str(passed)
        assert choice["viable"] == str(supported and passed)
    assert any(r["wait_pass"] == "True" and r["supported"] == "False" for r in contents("buffer"))
    paced = contents("depth")
    assert len(paced) == len(sizes) * 4 * 2
    assert {int(r["pages"]) for r in paced} == sizes
    for row in paced:
        assert row["supported"] == str(int(row["pages"]) <= 64)
        assert row["workers"] == "60"
        assert row["target_pct"] == "16"
        assert row["actual_wait_pct"] == ""
        assert float(row["buffer_gib"]) == pytest.approx(104 * int(row["pages"]) / 1024)
        assert float(row["service_s"]) == pytest.approx(20 * float(row["service_stress"]))
        if row["pages"] == "16":
            assert {k: row[k] for k in clocks[0]} in clocks[1:]
    with pytest.raises(ValueError, match="depth"):
        list(estimate.replay("original", [trial], actual, pages=128))
    with pytest.raises(ValueError, match="depth"):
        list(estimate.replay("initial", [trial], actual, pages=0))
