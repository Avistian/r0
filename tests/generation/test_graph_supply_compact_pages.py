"""Bound the storage of a deep long-stage queue using the declared sequence."""

import os
import sys
import time
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.variable_pool")


def chain(pool: Any, stage: str, pages: int) -> Any:
    curriculum = import_module("graph_supply.curriculum")
    cases = [
        replace(
            curriculum.Window(i, stage, 200 * i, 200, 101 + i).case(
                recipe="C128M6", balanced=True, measured=True
            ),
            workers=2,
            pages=pages,
        )
        for i in range(2)
    ]
    return pool.relay.Series(cases)


@pytest.mark.parametrize(("stage", "depth"), [("B", 96), ("B", 128), ("C", 128)])
def test_packed_chain_preserves_views_and_exact_sizes(pool: Any, stage: str, depth: int) -> None:
    series = chain(pool, stage, depth)
    case = series.cases[0]
    with pytest.raises(ValueError, match="staging pages"), pool.backing(case):
        pytest.fail("unknown shapes must not be trusted")
    with (
        pool.backing(case, series=series) as file,
        pool.Pages(case, file.fileno(), series=series) as pages,
    ):
        size = os.fstat(file.fileno()).st_size
        assert size == len(pages.memory) <= 64 * case.page_bytes
        groups = series.groups
        # A legal state with the final group using page zero and the first
        # group occupying the last available logical page.
        spans: list[tuple[int, int]] = []
        for gid, g in enumerate(groups[:depth]):
            x, s, y = pages.views(depth - 1 - gid, g.rows, g.width, len(g.slots), 4, gid=gid)
            start = x.ctypes.data
            stop = y.ctypes.data + y.nbytes
            assert stop - start == g.rows * len(g.slots) * (4 * g.width + 8)
            assert all(old_stop <= start or stop <= old_start for old_start, old_stop in spans)
            spans.append((start, stop))
            x[0, 0, 0] = gid + 1
            s[0, 0] = gid
            y[0, 0] = gid
        for gid, g in enumerate(groups[:depth]):
            x, s, y = pages.views(depth - 1 - gid, g.rows, g.width, len(g.slots), 4, gid=gid)
            assert (x[0, 0, 0], s[0, 0], y[0, 0]) == (gid + 1, gid, gid)
        g = groups[0]
        with pytest.raises(ValueError, match="shape"):
            pages.views(0, g.rows, max(1, g.width - 1), len(g.slots), 2, gid=0)
        with pytest.raises(ValueError, match="group"):
            pages.views(0, g.rows, g.width, len(g.slots), 2, gid=len(groups))


def test_long_queue_refuses_excess_budget_before_allocating(pool: Any) -> None:
    series = chain(pool, "C", 128)
    case = series.cases[0]
    worst = SimpleNamespace(rows=60_000, width=512, slots=(0, 1))
    # A packed claim never allows 128 worst-case batches to bypass the byte limit.
    series.groups = [worst] * 128
    with pytest.raises(ValueError, match="byte budget"), pool.backing(case, series=series):
        pytest.fail("oversized")
    for pages in (129, 256):
        other = chain(pool, "B", pages)
        with (
            pytest.raises(ValueError, match="staging pages"),
            pool.backing(other.cases[0], series=other),
        ):
            pytest.fail("too many pages")


def accept(bundle: Any, *, count: int, offset: int, emit: Any) -> list[Any]:
    pool = import_module("graph_supply.variable_pool")
    jobs: list[Any] = []
    for slot in bundle.slots:
        job = pool.variable.issue(
            slot, bundle.rows, count, offset, 0, None, role=pool.plan.Plan(60000, offset=0).role
        )
        emit(dict(**vars(job), width=bundle.width, status="accepted", attempt=0))
        dtype = np.int64 if job.classes else np.float32
        n = pool.context_size(bundle.rows)
        jobs.append(
            SimpleNamespace(
                values=np.full((bundle.rows, bundle.width), slot, np.float32),
                support=np.full(n, 1, dtype),
                labels=np.full(bundle.rows - n, 2, dtype),
                location=0.0,
                scale=1.0,
            )
        )
    return jobs


def test_recycled_packed_page_is_not_read_as_its_predecessor(pool: Any) -> None:
    series = chain(pool, "C", 65)
    # Force many tiny batches so the real workers recycle every page
    # repeatedly without allocating hundreds of MiB in a unit test.
    series.groups = [
        pool.variable.Group(400 + j, 2 + j % 7, (j,)) for _ in range(2) for j in range(200)
    ]
    series.ends = [200, 400]
    source = series.cases[0]
    assert len(series.groups) > source.pages
    emitted: list[Any] = []
    with (
        pool.backing(source, series=series) as data,
        pool.Pages(source, data.fileno(), series=series) as pages,
        pool.Farm(source, data.fileno(), emitted.append, series=series, make=accept) as farm,
    ):
        deadline = time.monotonic() + 120
        for pos in range(len(series.groups)):
            while (gid := series.pick(pos, farm.ready)) is None:
                farm.poll(deadline)
            job = farm.take(gid=gid)
            group = series.groups[gid]
            batch = pages.read(group, job)
            assert tuple(batch.values[:, 0, 0]) == group.slots
            assert np.all(batch.support == 1)
            assert np.all(batch.labels == 2)
            farm.release(gid)
            del batch
        farm.complete()
