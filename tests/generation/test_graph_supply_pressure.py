"""An address-ordered audit for short, wide Equal-weight tasks."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.pressure")


def test_choose_only_by_preassigned_shapes_in_distinct_windows(study: Any) -> None:
    tasks = [
        (20, 66, 300, 9, 10),
        (7, 75, 504, 10, 78),
        (7, 76, 504, 10, 2),
        (13, 65, 496, 9, 18),
        (11, 65, 496, 9, 17),
    ]
    assert study.select(iter(tasks), 3) == [tasks[4], tasks[3], tasks[1]]
    assert study.select(reversed(tasks), 3) == study.select(iter(tasks), 3)
    assert study.height(tasks[3], "original") == 65
    assert study.height(tasks[3], "floor") == 129
    with pytest.raises(ValueError, match="distinct windows"):
        study.select(iter(tasks), 5)
    with pytest.raises(ValueError, match="short-component"):
        study.height((10, 512, 512, 10, 31), "floor")


def test_parallel_clock_is_bounded_by_largest_job_and_work_per_lane(study: Any) -> None:
    assert study.estimate([3, 5, 7, 9, 12, 4, 8], 2) == (48, 36)
    assert study.estimate([2, 3], 8) == (5, 5)
    with pytest.raises(ValueError, match="wall time"):
        study.estimate([0, float("nan")], 1)


def test_refusals_grants_and_terminal_result_must_all_be_present(study: Any) -> None:
    case = study.validate_case
    layout = import_module("graph_supply.curriculum").Layout(
        (49_057_200, 822_400, 120_400), 3670001
    )
    job = (13, 65, 496, 9, 9240)
    source = case(layout, job)
    with pytest.raises(ValueError, match="shape or role"):
        case(layout, (13, 65, 497, 9, 9240))
    events: list[dict[str, Any]] = []
    ledger = study.campaign.Ledger(source.offset, source.count, events.append)
    for i in range(17):
        address = study.campaign.address(source.offset, source.count, 9240, i, ledger.grant)
        events.append(
            dict(
                slot=9240,
                rows=65,
                width=496,
                classes=9,
                group="equal",
                family=study.equal.CONTROL.proposal(address).family,
                attempt=i,
                address=address,
                status="refused" if i < 16 else "accepted",
                reason="unpredictable" if i < 16 else None,
                cpu=0.5,
                wall=1.0,
            )
        )
    result = study.audit(source, job, "original", events)
    assert result["attempts"] == 17
    assert result["grants"] == 1
    assert result["refusals"] == 16
    assert result["result"] == "accepted"
    assert result["parallel_s"] == 6
    for altered in (
        events[:-1],
        [*events[:16], events[-1]],
        events[1:],
        events[::-1],
        [*events[:-1], dict(events[-1], address=2)],
        [dict(events[0], status="accepted"), *events[1:]],
        [dict(events[0], reason=None), *events[1:]],
    ):
        with pytest.raises(ValueError, match="unfinished|admission|grant|attempt"):
            study.audit(source, job, "original", altered)
