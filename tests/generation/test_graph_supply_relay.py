"""An adjacent window may be prefetched but is never admitted before the boundary."""

import sys
import time
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def parts(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    pool = import_module("graph_supply.variable_pool")
    relay = import_module("graph_supply.relay")
    first = replace(pool.configuration("contextA"), count=200, workers=2, seed=82, pages=8)
    other = replace(first, seed=83, offset=first.offset + 42 * first.count)
    return pool, relay, (first, other)


def test_overlapped_windows_need_adjacent_ranges_and_matching_producer_settings(
    parts: tuple[Any, Any, Any],
) -> None:
    pool, relay, (a, b) = parts
    for bad in (
        replace(b, offset=a.offset),
        replace(b, seed=a.seed),
        replace(b, offset=b.offset + 200 * 42),
        replace(b, workers=4),
        replace(b, recipe="D"),
        pool.configuration("long25"),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            relay.Series((a, bad))
    joint = relay.Series((a, b))
    cut = len(a.series())
    assert joint.groups == a.series() + b.series()
    assert joint.total == 400
    assert [joint.index(i) for i in range(len(joint.groups))] == [0] * cut + [1] * len(b.series())
    assert joint.pick(0, [cut]) is None
    assert joint.pick(0, [cut, cut - 1]) == cut - 1
    assert joint.pick(cut, [cut]) == cut


def _make(bundle: Any, *, count: int, offset: int, emit: Any) -> list[Any]:
    pool = import_module("graph_supply.variable_pool")
    records: list[Any] = []
    for slot in bundle.slots:
        job = pool.variable.issue(slot, bundle.rows, count, offset, 0, None)
        emit(dict(**vars(job), width=bundle.width, status="accepted", attempt=0))
        dtype = np.int64 if job.classes else np.float32
        c = pool.context_size(bundle.rows)
        records.append(
            SimpleNamespace(
                values=np.full((bundle.rows, bundle.width), slot, np.float32),
                support=np.zeros(c, dtype),
                labels=np.zeros(bundle.rows - c, dtype),
                location=0.0,
                scale=1.0,
            )
        )
    return records


def test_one_farm_owns_both_windows_and_uses_each_own_primary_range(
    parts: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pool, relay, cases = parts
    series = relay.Series(cases)

    def simple(_bundle: Any) -> bool:
        return False

    monkeypatch.setattr(pool.speculative, "difficult", simple)
    rows: list[Any] = []
    with (
        pool.backing(cases[0]) as data,
        pool.Farm(cases[0], data.fileno(), rows.append, make=_make, series=series) as farm,
    ):
        assert len(farm.workers) == 2
        assert len(farm.groups) <= cases[0].pages
        deadline = time.monotonic() + 20
        while len(farm.ready) < len(series.groups):
            farm.poll(deadline)
        for pos in range(len(series.groups)):
            gid = series.pick(pos, farm.ready)
            meta = farm.take(gid=gid)
            base = cases[series.index(gid)].offset
            assert all(r["address"] == base + 17 * r["slot"] for r in meta["records"])
            farm.release(gid)
        farm.complete()
    assert len(rows) == len({r["address"] for r in rows}) == 400


def _learner(series: Any, fd: int, pipe: Any) -> None:
    import torch

    gpu = import_module("graph_supply.variable_gpu")
    case = series.cases[0]
    with gpu.Pages(case, fd) as pages:
        seen: list[bool] = []

        def update(batch: Any, *, last: bool, **options: Any) -> dict[str, Any]:
            if last:
                seen.append(bool(batch.classification))
            return dict(
                count=len(batch.values),
                classification=batch.classification,
                loss=0.1,
                grad_norm=1.0,
                window=len(batch.values),
                stepped=True,
                optimizer_step=1,
            )

        def boundary(position: int) -> None:
            assert sorted(seen) == [False, True]
            assert position in (0, 1)
            seen.clear()

        gpu.consume(
            case,
            pages,
            pipe,
            torch.device("cpu"),
            dict.fromkeys((False, True), SimpleNamespace(add=update, pending=0)),
            series=series,
            boundary=boundary,
        )
        assert not seen


def test_pinned_cross_window_handoff_commits_only_after_each_specialist_flushes(
    parts: tuple[Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import multiprocessing as mp

    pool, relay, cases = parts
    gpu = import_module("graph_supply.variable_gpu")

    def simple(_bundle: Any) -> bool:
        return False

    monkeypatch.setattr(pool.speculative, "difficult", simple)
    series = relay.Series(cases)
    ctx = mp.get_context("fork")

    def run(replay: Any = None) -> list[dict[str, Any]]:
        parent, child = ctx.Pipe()
        emitted: list[dict[str, Any]] = []
        with pool.backing(cases[0]) as data, parent, child:
            process = ctx.Process(target=_learner, args=(series, data.fileno(), child))
            process.start()
            child.close()
            try:
                stats = gpu.serve(
                    cases[0],
                    data.fileno(),
                    parent,
                    time.monotonic() + 15,
                    emitted.append,
                    series=series,
                    make=_make,
                    replay=replay,
                )
                process.join(10)
                assert process.exitcode == 0
            finally:
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
        assert stats["tables"] == 400
        assert stats["outcomes"] == {"accepted": 400}
        return emitted

    events = run()
    tape = series.replay(events)
    assert len(tape.order) == len(series.groups)
    assert tape.order == series.replay(run(tape)).order
    updates = [r for r in events if r["section"] == "update"]
    updates[0], updates[-1] = updates[-1], updates[0]
    with pytest.raises(ValueError, match="boundary"):
        series.replay(updates)
    with pytest.raises(ValueError, match="incomplete"):
        series.replay(events[:-1])


def test_extra_addresses_never_cross_an_adjacent_window(parts: tuple[Any, Any, Any]) -> None:
    _, relay, cases = parts
    series = relay.Series(cases)
    events: list[dict[str, Any]] = []
    a, b = series.ledgers(events.append, (), False)
    x = b.grant(4, 1)
    y = a.grant(4, 1)
    assert cases[0].offset < y < cases[1].offset < x
    assert [r["segment"] for r in events] == [1, 0]
    c, d = series.ledgers(events.append, events, True)
    assert (c.grant(4, 1), d.grant(4, 1)) == (y, x)
    with pytest.raises(ValueError, match="unrecorded input"):
        c.grant(4, 2)
    with pytest.raises(ValueError, match="invalid grant"):
        series.ledgers(events.append, [dict(events[0], segment=0)], True)
    with pytest.raises(ValueError, match="segment"):
        series.ledgers(events.append, [dict(events[0], segment=2)], True)
