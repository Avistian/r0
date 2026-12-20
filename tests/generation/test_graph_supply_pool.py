"""A page is immutable from the last producer write through the learner's ack."""

import os
import sys
import time
from collections import Counter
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


def _make(bundle: Any, *, count: int, offset: int, emit: Any) -> list[Any]:
    pool = import_module("graph_supply.variable_pool")
    examples: list[Any] = []
    for slot in bundle.slots:
        job = pool.variable.issue(slot, bundle.rows, count, offset, 0, None)
        emit(
            dict(
                **vars(job),
                width=bundle.width,
                status="refused",
                reason="test rejection",
                attempt=0,
            )
        )
        job = pool.variable.issue(slot, bundle.rows, count, offset, 1, None)
        emit(dict(**vars(job), width=bundle.width, status="accepted", attempt=1))
        dtype = np.int64 if job.classes else np.float32
        n = pool.context_size(bundle.rows)
        examples.append(
            SimpleNamespace(
                values=np.full((bundle.rows, bundle.width), slot, np.float32),
                support=np.full(n, slot + 1, dtype),
                labels=np.full(bundle.rows - n, slot + 2, dtype),
                location=0.0,
                scale=1.0,
            )
        )
    return examples


def _broken(bundle: Any, **kwargs: Any) -> list[Any]:
    raise RuntimeError("deliberate draw failure")


def _kill(bundle: Any, **kwargs: Any) -> list[Any]:
    os._exit(25)


def test_all_slots_reach_the_correct_tables_with_two_pages_and_three_producers(pool: Any) -> None:
    case = replace(pool.configuration("variable24"), count=200, assigned=False, workers=3, pages=2)
    emitted: list[dict[str, Any]] = []
    seen: list[int] = []
    with (
        pool.backing(case) as data,
        pool.Pages(case, data.fileno()) as reader,
        pool.Farm(case, data.fileno(), emitted.append, make=_make) as farm,
    ):
        assert len(farm.groups) > case.pages
        deadline = time.monotonic() + 60
        while len(seen) < case.count:
            while not farm.ready:
                farm.poll(deadline)
            job = farm.take()
            group = farm.groups[job["gid"]]
            batch = reader.read(group, job)
            batch.check(len(group.slots), group.rows, group.width)
            for i, slot in enumerate(group.slots):
                assert batch.records[i]["slot"] == slot
                assert (batch.values[i] == slot).all()
                assert (batch.support[i] == slot + 1).all()
                assert (batch.labels[i] == slot + 2).all()
                seen.append(slot)
            with pytest.raises(ValueError, match="acknowledg"):
                farm.release(job["gid"] + 1)
            farm.release(job["gid"])
        farm.complete()
    assert sorted(seen) == list(range(200))
    attempts = [r for r in emitted if r["section"] == "attempt"]
    assert Counter(r["status"] for r in attempts) == {"refused": 200, "accepted": 200}
    assert len({r["address"] for r in attempts}) == 400


@pytest.mark.parametrize(
    ("make", "message"), [(_broken, "deliberate draw failure"), (_kill, "worker exit")]
)
def test_failure_never_publishes_a_partial_batch(pool: Any, make: Any, message: str) -> None:
    case = replace(pool.configuration("variable24"), count=200, assigned=False, workers=1, pages=2)
    emitted: list[dict[str, Any]] = []
    with (
        pool.backing(case) as data,
        pool.Farm(case, data.fileno(), emitted.append, make=make) as farm,
    ):
        with pytest.raises(RuntimeError, match=message):
            farm.poll(time.monotonic() + 30)
        assert not farm.ready
        assert emitted[-1]["section"] == "failure"
        assert emitted[-1]["slots"]


def test_cannot_present_a_mixed_task_group_or_an_oversized_page(pool: Any) -> None:
    case = replace(pool.configuration("variable24"), pages=2)
    with pool.backing(case) as data, pool.Pages(case, data.fileno()) as pages:
        group = pool.variable.Group(4096, 512, (10, 12))
        with pytest.raises(ValueError, match="capacity"):
            pages.read(
                group, dict(page=0, records=[dict(slot=10, classes=2), dict(slot=12, classes=2)])
            )
        with pytest.raises(ValueError, match="classes"):
            pages.read(
                replace(group, rows=64),
                dict(page=0, records=[dict(slot=10, classes=2), dict(slot=12, classes=0)]),
            )
        with pytest.raises(ValueError, match="page"):
            pages.read(
                replace(group, rows=64),
                dict(page=2, records=[dict(slot=10, classes=2), dict(slot=12, classes=2)]),
            )


def _consume(case: Any, fd: int, pipe: Any) -> None:
    pool = import_module("graph_supply.variable_pool")
    gpu = import_module("graph_supply.variable_gpu")
    import torch

    with pool.Pages(case, fd) as pages:

        def update(batch: Any, *, last: bool, **options: Any) -> dict[str, Any]:
            return dict(
                count=len(batch.values),
                classification=batch.classification,
                loss=0.5,
                grad_norm=1.0,
                window=len(batch.values),
                stepped=True,
                optimizer_step=1,
            )

        gpu.consume(
            case,
            pages,
            pipe,
            torch.device("cpu"),
            dict.fromkeys((False, True), SimpleNamespace(add=update)),
        )


@pytest.mark.parametrize("phase", ["variable24", "packed24"])
def test_timed_handoff_uses_precommitted_group_order_and_counts_all_slots(
    pool: Any, phase: str
) -> None:
    import multiprocessing as mp

    gpu = import_module("graph_supply.variable_gpu")
    case = replace(pool.configuration(phase), count=200, assigned=False, workers=3, pages=2)
    emitted: list[dict[str, Any]] = []
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe()
    with pool.backing(case) as data, parent, child:
        process = ctx.Process(target=_consume, args=(case, data.fileno(), child))
        process.start()
        child.close()
        try:
            stats = gpu.serve(
                case, data.fileno(), parent, time.monotonic() + 60, emitted.append, make=_make
            )
            process.join(20)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    assert stats["tables"] == 200
    assert stats["seconds"] >= stats["wait_s"]
    assert stats["wait_s"] > 0
    assert stats["mfu"] > 0
    assert stats["outcomes"] == {"accepted": 200, "refused": 200}
    rows = [r for r in emitted if r["section"] == "update"]
    assert [r["gid"] for r in rows] == list(range(len(rows)))
    if phase == "packed24":
        assert stats["peak_ready_tables"] > 0
        assert stats["peak_in_flight"] <= 200
        assert all(r["pinned"] is False for r in rows)
        assert sorted(k for r in rows for k in r["slots"]) == list(range(200))
        assert stats["full_copy_s"] == pytest.approx(sum(r["full_copy_s"] for r in rows))
    assert len({address for r in rows for address in r["addresses"]}) == 200
    assert sum(r["count"] for r in rows) == 200
    assert sum(r["wait_s"] for r in rows) == pytest.approx(stats["wait_s"])
    assert sum(r["wait_s"] + r["train_s"] for r in rows) == pytest.approx(stats["seconds"])


def test_variable_probe_costs_include_both_cpu_processes_and_have_no_retries(pool: Any) -> None:
    budget = import_module("graph_supply.gpu_budget")
    for phase in ("variable16", "variable24", "variable32", "shared24"):
        config = pool.configuration(phase)
        assert config.shared == phase.startswith("shared")
        assert not config.assigned
        resources = budget.resources(phase)
        assert resources["cpu"] == (config.workers + 2,) * 2
        assert resources["memory"] == ((config.workers + 2) * 2048,) * 2
        assert resources["retries"] == 0
        assert resources["max_containers"] == 1
        assert budget.maximum_usd(phase) < 2


def test_calibrated_loader_keeps_every_page_and_reports_capacity(pool: Any) -> None:
    base = pool.configuration("packed24")
    assert base.pages == 64
    assert base.workers + 3 == 24
    assert base.calibrated
    case = replace(base, count=400, pages=4, workers=3)
    emitted: list[dict[str, Any]] = []
    with (
        pool.backing(case) as data,
        pool.Farm(case, data.fileno(), emitted.append, make=_make) as farm,
    ):
        total = 0
        deadline = time.monotonic() + 80
        for i, group in enumerate(farm.groups):
            while i not in farm.ready:
                farm.poll(deadline)
            job = farm.take(gid=i)
            assert job["gid"] == i
            total += len(group.slots)
            farm.release(i)
        farm.complete()
        assert total == case.count
        assert 0 < farm.peak_ready_tables <= farm.peak_in_flight <= total
        assert farm.peak_in_flight == max(
            sum(len(g.slots) for g in farm.groups[i : i + case.pages])
            for i in range(len(farm.groups))
        )


def test_packed_gpu_budget_and_phase(pool: Any) -> None:
    gpu = import_module("graph_supply.gpu_budget")
    from decimal import Decimal

    settings = gpu.resources("packed24")
    assert gpu.maximum_usd("packed24") < Decimal("2")
    assert settings["cpu"] == (24, 24)
    assert settings["max_containers"] == 1
    assert settings["retries"] == 0


def test_rolling_can_feed_ready_groups_first_and_still_train_every_slot(
    pool: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import multiprocessing as mp

    gpu = import_module("graph_supply.variable_gpu")
    case = pool.Rolling(3, count=200, pages=2, prefill=1)
    groups = case.series()
    ctx = mp.get_context("fork")
    unblock = ctx.Event()

    def easy(bundle: Any) -> bool:
        return False

    monkeypatch.setattr(pool.speculative, "difficult", easy)
    first = groups[0].slots[0]

    def make(bundle: Any, **kwargs: Any) -> list[Any]:
        if first in bundle.slots:
            assert unblock.wait(10)
        return _make(bundle, **kwargs)

    rows: list[dict[str, Any]] = []

    def record(row: dict[str, Any]) -> None:
        rows.append(row)
        if row["section"] == "buffer":
            unblock.set()

    def ready(fd: int, connection: Any) -> None:
        connection.send(("ready", [dict(section="compiled")]))
        _consume(case, fd, connection)

    parent, child = ctx.Pipe()
    with pool.backing(case) as data, parent, child:
        process = ctx.Process(target=ready, args=(data.fileno(), child))
        process.start()
        child.close()
        try:
            stats = gpu.serve(
                case,
                data.fileno(),
                parent,
                time.monotonic() + 30,
                record,
                make=make,
                wait_for_device=True,
            )
            process.join(20)
            assert process.exitcode == 0
        finally:
            unblock.set()
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    assert stats["tables"] == 200
    assert stats["outcomes"] == dict(accepted=200, refused=200)
    assert stats["extra"] == {}
    assert sum(r["section"] == "compiled" for r in rows) == 1
    consumed = [r for r in rows if r["section"] == "update"]
    pages = [r for r in rows if r["section"] == "buffer"]
    assert consumed[0]["gid"] == 1
    assert sorted(r["gid"] for r in consumed) == list(range(len(groups)))
    assert [r["gid"] for r in consumed] == [min(r["ready"]) for r in pages]
    assert [r["slots"] for r in consumed] == [list(groups[r["gid"]].slots) for r in pages]
    assert sorted(slot for r in consumed for slot in r["slots"]) == list(range(200))

    # A complete retry must reproduce this delivery order, even when group
    # zero is no longer blocked. Every record must match before learner use.
    replay = import_module("graph_supply.input_replay").Schedule(case, rows)
    repeated: list[dict[str, Any]] = []
    parent, child = ctx.Pipe()
    with pool.backing(case) as data, parent, child:
        process = ctx.Process(target=_consume, args=(case, data.fileno(), child))
        process.start()
        child.close()
        try:
            gpu.serve(
                case,
                data.fileno(),
                parent,
                time.monotonic() + 30,
                repeated.append,
                make=_make,
                replay=replay,
            )
            process.join(20)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    assert [(r["gid"], r["input_sha256"]) for r in repeated if r["section"] == "update"] == [
        (r["gid"], r["input_sha256"]) for r in consumed
    ]


def _assisted(bundle: Any, **kwargs: Any) -> list[Any]:
    import torch

    kernels = import_module("graph_supply.kernels")
    with torch.inference_mode():
        x = torch.arange(80, dtype=torch.float32).reshape(20, 4)
        actual = kernels._dense(x, x, 3.2)
        assert torch.equal(actual, torch.cdist(x, x, 3.2))
    return _make(bundle, **kwargs)


def test_one_farm_shares_a_fixed_number_of_spare_cores_between_real_processes(
    pool: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    distances = import_module("graph_supply.distances")
    case = replace(pool.configuration("long25"), workers=2, pages=2, count=200)
    monkeypatch.setattr(distances, "THRESHOLD", 1)
    groups = [pool.variable.Group(512, 4, (s,)) for s in range(case.count)]

    def fixed_groups(_case: Any) -> list[Any]:
        return groups

    monkeypatch.setattr(pool.Tall, "series", fixed_groups)
    emitted: list[dict[str, Any]] = []
    with (
        pool.backing(case) as data,
        pool.Farm(case, data.fileno(), emitted.append, make=_assisted, spares=2) as farm,
    ):
        deadline = time.monotonic() + 60
        for _ in groups:
            while not farm.ready:
                farm.poll(deadline)
            job = farm.take()
            farm.release(job["gid"])
        farm.complete()
        report = farm.assistance()
        assert report["spares"] == 2
        assert 1 <= report["splits"] <= case.count
        assert report["splits"] <= report["extra_tasks"] <= 2 * report["splits"]
    assert sum(r["status"] == "accepted" for r in emitted) == case.count
    for invalid in [True, -1, 5]:
        with pytest.raises(ValueError, match="CPU"):
            pool.Farm(case, -1, emitted.append, spares=invalid)
    with pytest.raises(ValueError, match="long"):
        pool.Farm(pool.configuration("variable24"), -1, emitted.append, spares=1)
