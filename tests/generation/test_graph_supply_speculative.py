"""Parallel admission chooses by address order and charges all extra work."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def speculative(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.speculative")


def test_out_of_order_successes_cannot_replace_the_first_accepted_proposal(
    speculative: Any,
) -> None:
    search = speculative.Search("table", lanes=4, serial=0)
    assert [search.start() for _ in range(4)] == [0, 1, 2, 3]
    assert not search.available
    search.finish(1, dict(attempt=2, status="accepted"), "later")
    assert not search.available
    search.finish(3, dict(attempt=0, status="refused", reason="missing_context_class"), None)
    search.finish(2, dict(attempt=1, status="accepted"), "first")
    assert not search.done
    search.finish(0, dict(attempt=3, status="refused", reason="target_copy"), None)
    assert search.done
    assert search.winner == "first"
    assert [(s, w, r["attempt"]) for s, w, r in search.outcomes()] == [
        ("attempt", 3, 0),
        ("attempt", 2, 1),
        ("extra-attempt", 1, 2),
        ("extra-attempt", 0, 3),
    ]
    with pytest.raises(ValueError, match="unassigned"):
        search.finish(2, dict(attempt=1, status="accepted"), "duplicate")
    with pytest.raises(ValueError, match="available"):
        search.start()


def test_no_speculative_work_for_easy_cases_and_no_unbounded_refusals(speculative: Any) -> None:
    search = speculative.Search("table", lanes=4, serial=3, limit=5)
    for i in range(3):
        assert search.start() == i
        assert not search.available
        search.finish(7, dict(attempt=i, status="refused", reason="constant_target"), None)
    assert [search.start(), search.start()] == [3, 4]
    assert not search.available
    for i in (4, 3):
        search.finish(7, dict(attempt=i, status="refused", reason="target_copy"), None)
    assert search.done
    assert search.winner is None
    assert [r["attempt"] for _, _, r in search.outcomes()] == list(range(5))


def test_all_trials_are_visible_in_a_process_pool_including_late_results(
    speculative: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from multiprocessing import get_context

    import numpy as np

    pool = import_module("graph_supply.variable_pool")
    source = import_module("graph_supply.source")
    slot = next(
        i
        for i in range(200)
        if speculative.strata.role(i)[0] == "equal" and speculative.strata.role(i)[1] > 2
    )
    group = pool.variable.Group(64, 32, (slot,))

    def inventory(self: Any) -> list[Any]:
        return [group]

    monkeypatch.setattr(pool.Rolling, "series", inventory)
    case = pool.Rolling(3, count=200, pages=2, lanes=3)
    address = pool.variable.issue(slot, 64, 200, case.offset, 0, None).address
    later = get_context("fork").Event()

    def produce(job: Any, *, width: int) -> tuple[Any, dict[str, Any]]:
        n = job.address - address
        if n < 4:
            return None, dict(**vars(job), width=width, status="refused", reason="screen")
        if n == 4:
            assert later.wait(10)
        else:
            later.set()
        table = source.Example(
            np.full((64, width), n, np.float32),
            np.zeros(48, np.int64),
            np.ones(16, np.int64),
            0.0,
            1.0,
        )
        return table, dict(**vars(job), width=width, status="accepted")

    monkeypatch.setattr(speculative.plan, "produce", produce)
    events: list[dict[str, Any]] = []
    with (
        pool.backing(case) as data,
        pool.Pages(case, data.fileno()) as pages,
        pool.Farm(case, data.fileno(), events.append) as farm,
    ):
        end = time.monotonic() + 30
        while not farm.ready:
            farm.poll(end)
        job = farm.take()
        assert job["records"][0]["address"] == address + 4
        assert np.all(pages.read(group, job).values == 4)
        assert farm.outcomes == dict(accepted=1, refused=4)
        assert farm.extra == dict(accepted=2)
        assert [r["section"] for r in events] == ["attempt"] * 5 + ["extra-attempt"] * 2
        assert [r["attempt"] for r in events] == list(range(7))
        farm.release(0)
        assert not farm.busy
        assert not farm.board.open
        assert not farm.board.active
        # The test provides only one slot out of the committed 200.
        with pytest.raises(ValueError, match="incomplete"):
            farm.complete()


@pytest.mark.parametrize("recipe", ["L", "C", "D"])
def test_stream_comparisons_keep_all_proposals_and_a_fixed_cost(
    speculative: Any,
    recipe: str,
) -> None:
    pool = import_module("graph_supply.variable_pool")
    budget = import_module("graph_supply.gpu_budget")
    from dataclasses import replace

    phase = "stream" + recipe
    case = pool.configuration(phase)
    assert case == pool.Rolling(61, recipe=recipe)
    assert case.series() == replace(pool.configuration("packed24"), recipe=recipe).series()
    opts = budget.resources(phase)
    assert opts["max_containers"] == 1
    assert opts["retries"] == 0
    assert opts["cpu"] == (case.workers + 3, 64)
    assert budget.maximum_usd(phase) < 2
    if recipe != "L":
        fresh = pool.configuration(phase + "2")
        assert fresh.seed != case.seed
        last = speculative.variable.issue(
            9999, 100, 10000, case.offset, speculative.variable.LIMIT - 1, None
        )
        assert fresh.offset > last.address % 10**9
        assert budget.maximum_usd(phase + "2") < 2


def test_audit_catches_extra_proposals_that_change_the_winner_or_hide_refusals(
    speculative: Any,
) -> None:
    audit = import_module("graph_supply_audit.variable")
    pool = import_module("graph_supply.variable_pool")
    case = pool.Rolling(3, count=200)
    slot = next(
        i
        for i in range(200)
        if speculative.strata.role(i)[0] == "equal" and speculative.strata.role(i)[1] > 2
    )
    job = speculative.variable.issue(slot, 64, case.count, case.offset, 5, None)
    chosen = {slot: dict(gid=7, rows=64, width=32, attempt=4)}
    proposal: dict[str, Any] = dict(
        **vars(job),
        width=32,
        attempt=5,
        worker=0,
        gid=7,
        cpu=0.5,
        wall=0.55,
        status="refused",
        reason="target_copy",
    )
    counts = dict(refused=1)
    assert audit.extras(case, chosen, [proposal], counts) == dict(
        extra_accepted=0, extra_refused=1, extra_cpu_s=0.5
    )
    for changes in (
        dict(attempt=4),
        dict(attempt=6),
        dict(width=64),
        dict(reason=None),
        dict(gid=2),
    ):
        with pytest.raises(ValueError, match="speculative"):
            audit.extras(case, chosen, [{**proposal, **changes}], counts)
    with pytest.raises(ValueError, match="speculative"):
        audit.extras(case, chosen, [], counts)


@pytest.mark.parametrize("with_overflow", [False, True])
def test_strict_replay_speculates_only_within_the_original_address_pages(
    speculative: Any, with_overflow: bool
) -> None:
    from collections import deque

    pool = import_module("graph_supply.variable_pool")
    campaign = import_module("graph_supply.campaign")
    case = pool.Rolling(4, count=200, pages=2, lanes=3, offset=campaign.FIRST)
    slot = next(
        i
        for i in range(200)
        if speculative.strata.role(i)[0] == "equal" and speculative.strata.role(i)[1] > 2
    )
    group = pool.variable.Group(64, 32, (slot,))
    task = pool.Task(0, 0, 1, (0,), group)
    grants: list[dict[str, Any]] = []
    if with_overflow:
        campaign.Ledger(case.offset, case.count, grants.append).grant(slot, 1)
    events: list[dict[str, Any]] = []
    farm = pool.Farm(case, -1, events.append, replay=grants, strict_replay=True)
    board = farm.board
    assert board.add(task)
    empty: deque[Any] = deque()
    for i in range(15):
        p = board.take(empty)
        assert p.attempt == i
        assert (
            board.accept(p, 0, dict(slot=slot, attempt=i, status="refused", reason="screen"), None)
            is None
        )
    winner = board.take(empty)
    assert winner.attempt == 15
    # In the original zero-grant run this worker happened to answer immediately.
    # This time the supervisor tries to fill an idle lane before seeing that reply.
    if not with_overflow:
        assert board.take(empty) is None
    search = board.accept(winner, 0, dict(slot=slot, attempt=15, status="accepted"), "first")
    # The converse can happen too. Account for the saved grant even if the
    # re-run finds the first success earlier than the original workers did.
    if with_overflow:
        assert search is None
        extra = board.take(empty)
        assert extra.attempt == 16
        search = board.accept(extra, 1, dict(slot=slot, attempt=16, status="accepted"), "late")
    assert events == grants
    assert search.winner == "first"
    assert search.done
    assert board.take(empty) is None
    rows = list(search.outcomes())
    assert len(rows) == 16 + int(with_overflow)
    assert [r[0] for r in rows] == ["attempt"] * 16 + ["extra-attempt"] * int(with_overflow)
    campaign.verify(case, grants, [r[2] for r in rows])
