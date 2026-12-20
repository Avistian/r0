"""The long-stage timing audit never invents admission or training events."""

import sys
from importlib import import_module
from typing import Any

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
