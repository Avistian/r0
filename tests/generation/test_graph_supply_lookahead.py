"""An address-only scheduling hint cannot change admission or candidate order."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.variable_pool")


def test_defer_no_late_exact_gp_behind_ordinary_tasks(pool: Any) -> None:
    # First proposal for the 560 x 64 Equal-weight slot took 25s on the recorded host.
    old = pool.configuration("holdC2")
    case = replace(pool.configuration("ramC"), seed=old.seed, offset=old.offset)
    assert case.pages == 64
    assert case.pages * case.page_bytes <= 1 << 30
    assert case.series() == old.series()
    groups = [
        pool.variable.Group(560, 64, (0,)),
        pool.variable.Group(560, 64, (38200,)),
    ]
    events: list[dict[str, Any]] = []
    farm = pool.Farm(case, -1, events.append)
    farm.groups = groups
    farm._open(0)
    farm._open(1)
    ordered = [farm.board.take(farm.queue), farm.board.take(farm.queue)]
    assert [t.gid for t in ordered] == [1, 0]
    assert farm.board.take(farm.queue) is None
    assert not events
    bundle = ordered[0].bundle
    assert bundle.slots == (38200,)
    job = pool.variable.issue(38200, bundle.rows, case.count, case.offset, 0, None)
    assert job.address == 4246453048
    assert job.group == "equal"
    assert job.classes == 10


def test_gp_hint_skips_unavailable_exact_gp_and_does_not_probe_extra_keys(
    pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = pool.configuration("ramC")
    board = pool.speculative.Board(case)
    calls: list[int] = []

    def spy(address: int) -> Any:
        calls.append(address)
        return type("Proposal", (), {"family": "analytic/rff"})

    source = import_module("graph_supply.equal")
    monkeypatch.setattr(source.CONTROL.__class__, "proposal", staticmethod(spy))
    assert not board.early(pool.variable.Group(1025, 64, (38200,)))
    assert not board.early(pool.variable.Group(1000, 64, (0,)))
    assert not calls
    assert not board.early(pool.variable.Group(1024, 64, (38200,)))
    expected = [pool.campaign.address(case.offset, case.count, 38200, i, None) for i in range(4)]
    assert calls == expected
    assert not pool.speculative.Board(pool.configuration("holdC2")).early(
        pool.variable.Group(1024, 64, (38200,))
    )
    assert calls == expected


def test_prioritize_wide_cases_and_late_gp_without_reassigning_slots(pool: Any) -> None:
    old = pool.configuration("ramC")
    case = replace(pool.configuration("ramC2"), seed=old.seed, offset=old.offset)
    assert case.series() == old.series()
    groups = [
        pool.variable.Group(256, 96, (0,)),
        pool.variable.Group(658, 63, (35799,)),  # GP on the fifteenth attempt
        pool.variable.Group(588, 170, (34980,)),  # 67 attempts for rare binary
        pool.variable.Group(1800, 64, (38200,)),  # GP unavailable above 1,024
    ]
    baseline = pool.speculative.Board(old)
    assert not any(baseline.early(g) for g in groups)
    assert not baseline.early(pool.variable.Group(658, 121, (35799,)))
    events: list[dict[str, Any]] = []
    farm = pool.Farm(case, -1, events.append)
    farm.groups = groups
    assert farm.board.early(pool.variable.Group(658, 121, (35799,)))
    assert not farm.board.early(pool.variable.Group(588, 95, (34980,)))
    assert not farm.board.early(pool.variable.Group(1800, 63, (38200,)))
    for index in range(len(groups)):
        farm._open(index)
    assert [farm.board.take(farm.queue).bundle for _ in groups] == [
        groups[3],
        groups[2],
        groups[1],
        groups[0],
    ]
    assert farm.board.take(farm.queue) is None
    assert not events
