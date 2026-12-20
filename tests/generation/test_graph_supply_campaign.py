"""Show that streamed proposals fit the 32-bit graph seed space for 50 million slots."""

import json
import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def campaign(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.campaign")


def test_first_and_last_table_blocks_are_disjoint_and_leave_schema_seeds_free(
    campaign: Any,
) -> None:
    pool = import_module("graph_supply.variable_pool")
    assert campaign.start(0) == 2**31
    assert campaign.start(50_000_000) <= 2**32
    first = campaign.start(0)
    end = campaign.start(49_960_000)
    assert end == pool.configuration("holdC2").offset
    assert campaign.start(40000) < end

    def check(offset: int) -> None:
        saved: list[dict[str, Any]] = []
        layout = campaign.Ledger(offset, 40000, saved.append)
        values = {
            pool.variable.issue(slot, 4096, 40000, offset, i, None, overflow=layout.grant).address
            for slot in (0, 1, 39999)
            for i in range(2048)
        }
        assert len(values) == 6144
        assert min(values) == offset
        assert max(values) < offset + 40000 * campaign.STRIDE
        assert all(0 <= v ^ 0x80000000 < 2**31 for v in values)
        assert len(saved) == 3 * 127

        def reject(row: Any) -> None:
            pytest.fail("unexpected grant")

        layout2 = campaign.Ledger(offset, 40000, reject, replay=json.loads(json.dumps(saved)))
        alternate = {
            pool.variable.issue(slot, 4096, 40000, offset, i, None, overflow=layout2.grant).address
            for slot in (39999, 1, 0)
            for i in reversed(range(2048))
        }
        assert alternate == values

    check(first)
    check(end)
    with pytest.raises(ValueError, match="range"):
        campaign.Ledger(campaign.start(49_960_200), 40000, print)


def test_overflow_is_bounded_and_tampered_or_unused_grants_do_not_replay(campaign: Any) -> None:
    rows: list[dict[str, Any]] = []
    first = campaign.start(0)
    layout = campaign.Ledger(first, 200, rows.append)
    for slot in range(200):
        assert layout.grant(slot, 1) == layout.grant(slot, 1)
    assert len(rows) == 200
    with pytest.raises(ValueError, match="preceding"):
        layout.grant(3, 3)
    with pytest.raises(ValueError, match="replay"):
        campaign.Ledger(first, 200, print, replay=[rows[0], rows[0]])
    with pytest.raises(ValueError, match="replay"):
        campaign.Ledger(first, 200, print, replay=[dict(rows[0], first=0)])

    def exhaust() -> None:
        for slot in range(200):
            layout.grant(slot, 2)

    with pytest.raises(RuntimeError, match="exhausted"):
        exhaust()
    assert len(rows) == (200 * (campaign.STRIDE - campaign.PAGE_STRIDE)) // campaign.PAGE_STRIDE


def test_overflow_survives_reversed_admission_records_and_rejects_missing_pages(
    campaign: Any,
) -> None:
    pool = import_module("graph_supply.variable_pool")
    case = pool.Rolling(3, count=200, offset=campaign.start(0))
    log: list[dict[str, Any]] = []
    ledger = campaign.Ledger(case.offset, case.count, log.append)
    attempts: list[dict[str, Any]] = [
        dict(
            **vars(pool.variable.issue(3, 400, 200, case.offset, i, None, overflow=ledger.grant)),
            attempt=i,
        )
        for i in range(39)
    ]
    assert len(log) == 2
    replay = campaign.verify(case, log, list(reversed(attempts)))
    assert replay(3, 2) == log[1]["first"]
    with pytest.raises(ValueError, match="coverage"):
        campaign.verify(case, log, attempts[:32])
    with pytest.raises(ValueError, match="coverage"):
        campaign.verify(case, log[:1], attempts)


def test_first_retry_page_crosses_process_boundary_for_serial_and_parallel_draws(
    campaign: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from types import SimpleNamespace

    import numpy as np

    pool = import_module("graph_supply.variable_pool")
    case = pool.Rolling(4, count=200, offset=campaign.start(49_999_800), pages=2, lanes=3)

    def series(self: Any) -> list[Any]:
        return [
            pool.variable.Group(
                64, 32, tuple(i for i in range(200) if bool(case.role(i)[1]) == head)
            )
            for head in (True, False)
        ]

    monkeypatch.setattr(pool.Rolling, "series", series)

    def draw(job: Any, *, width: int, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        if job.address < case.offset + case.count * campaign.PAGE_STRIDE:
            return None, dict(**vars(job), width=width, status="refused", reason="test")
        dtype = np.int64 if job.classes else np.float32
        table = SimpleNamespace(
            values=np.full((64, width), job.slot, np.float32),
            support=np.zeros(48, dtype),
            labels=np.zeros(16, dtype),
            location=0.0,
            scale=1.0,
        )
        return table, dict(**vars(job), width=width, status="accepted")

    original = pool.speculative.Probe.execute

    def note(self: Any, case: Any, **kwargs: Any) -> tuple[Any, Any]:
        row, data = original(self, case, **kwargs)
        return dict(row, parallel=True), data

    monkeypatch.setattr(pool.speculative.Probe, "execute", note)
    monkeypatch.setattr(pool.plan, "produce", draw)
    events: list[dict[str, Any]] = []
    with pool.backing(case) as f, pool.Farm(case, f.fileno(), events.append) as farm:
        stop = time.monotonic() + 40
        for _ in range(2):
            while not farm.ready:
                farm.poll(stop)
            job = farm.take()
            farm.release(job["gid"])
        farm.complete()
        assert farm.outcomes == dict(accepted=200, refused=3200)
        assert any(row.get("parallel") and row["attempt"] == 16 for row in events)
    grants = [r for r in events if r["section"] == "grant"]
    attempts = [r for r in events if r["section"] in ("attempt", "extra-attempt")]
    assert len(grants) == 200
    assert len(set(r["address"] for r in attempts)) == len(attempts)
    callback = campaign.verify(case, grants, attempts)
    assert all(
        r["address"] == campaign.address(case.offset, case.count, r["slot"], r["attempt"], callback)
        for r in attempts
    )


def test_after_overflow_another_worker_can_finish_the_suffix_on_the_original_page(
    campaign: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from multiprocessing import get_context
    from types import SimpleNamespace

    import numpy as np

    pool = import_module("graph_supply.variable_pool")
    case = pool.Extended(2, count=200, offset=campaign.start(0), recipe="C128M6", pages=2)
    order = [s for s in range(200) if case.role(s)[2] == "rare"][:5]
    slow = order[1]
    group = pool.variable.Group(128, 4, tuple(reversed(order)))

    def series(self: Any) -> list[Any]:
        return [group]

    monkeypatch.setattr(pool.Extended, "series", series)
    released = get_context("fork").Event()

    def draw(self: Any, job: Any, *, width: int) -> tuple[Any, dict[str, Any]]:
        if job.slot == slow and job.address < case.offset + case.count * campaign.PAGE_STRIDE:
            return None, dict(**vars(job), width=width, status="refused", reason="test")
        if job.slot == order[2]:
            released.set()
        overlap = bool(job.slot == slow and released.wait(3))
        data = SimpleNamespace(
            values=np.full((128, width), job.slot, np.float32),
            support=np.zeros(96, np.int64),
            labels=np.ones(32, np.int64),
            location=0.0,
            scale=1.0,
        )
        return data, dict(**vars(job), width=width, status="accepted", overlap=overlap)

    monkeypatch.setattr(pool.reuse.Producer, "__call__", draw)
    log: list[dict[str, Any]] = []
    with (
        pool.backing(case) as f,
        pool.Pages(case, f.fileno()) as pages,
        pool.Farm(case, f.fileno(), log.append) as farm,
    ):
        stop = time.monotonic() + 30
        while not farm.ready:
            farm.poll(stop)
        result = farm.take()
        data = pages.read(group, result)
        assert tuple(data.values[:, 0, 0].tolist()) == group.slots
        del data
        farm.release(0)
        assert not farm.busy
        assert farm.outcomes == dict(accepted=5, refused=16)
    events = [r for r in log if r["section"] == "attempt"]
    records = {r["slot"]: r for r in events if r["status"] == "accepted"}
    grants = [r for r in log if r["section"] == "grant"]
    assert records[slow]["overlap"]
    assert records[slow]["worker"] != records[order[2]]["worker"]
    assert records[order[3]]["origin"] == records[order[2]]["address"]
    # Reconstruct the exact sequential jobs with the retained overflow grants.
    overflow = campaign.verify(case, grants, events)
    previous = None
    for slot in order:
        calls = [r for r in events if r["slot"] == slot]
        for i, row in enumerate(calls):
            job = pool.variable.issue(slot, 128, 200, case.offset, i, previous, overflow=overflow)
            assert job.address == row["address"]
            assert getattr(job, "origin", None) == row.get("origin")
            previous = row if row["status"] == "accepted" else None
