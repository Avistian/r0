"""Separate samples from one graph retain separate supports, screens and identities."""

import sys
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch


@pytest.fixture
def graph(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.graph")


def test_a_single_fit_emits_at_most_four_fresh_tables_and_screens_each_support(
    graph: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits: list[int] = []
    sizes: list[int] = []
    supports: list[np.ndarray] = []

    class Frozen:
        dag: dict[int, list[int]] = {0: []}

        def __call__(self, n: int) -> dict[str, torch.Tensor]:
            offset = sum(sizes)
            sizes.append(n)
            x = torch.arange(offset, offset + n, dtype=torch.float32)
            return {"x0": x, "y": x % 2}

    frozen = Frozen()

    def sample(n: int) -> Any:
        fits.append(n)
        state.graph = frozen
        return SimpleNamespace(tensors=frozen(n))

    def screen(x: np.ndarray, y: np.ndarray) -> None:
        assert len(y) == len(x) == 3072
        np.testing.assert_array_equal(y, x[:, 0] % 2)
        supports.append(x)

    def seeded(seed: int) -> Any:
        return nullcontext()

    def capture(**kw: Any) -> Any:
        state.graph = None
        return nullcontext(state)

    def properties(q: Any, n: int) -> int:
        return n

    def source(q: Any) -> Any:
        return SimpleNamespace(sample=sample)

    state = SimpleNamespace(graph=None, disjoint=0)
    monkeypatch.setattr(graph, "seeded", seeded)
    monkeypatch.setattr(graph, "_capture", capture)
    monkeypatch.setattr(graph, "_properties", properties)
    monkeypatch.setattr(graph, "_source", source)
    q = graph.Request(20, 4096, (0,), 2)
    with graph.fitted(q) as emit:
        draws = [emit(screen=screen) for _ in range(4)]
        with pytest.raises(ValueError, match="draw limit"):
            emit(screen=screen)
    with pytest.raises(RuntimeError, match="closed"):
        emit()
    assert fits == [4096]
    assert sizes == [4096] * 4
    np.testing.assert_array_equal(np.concatenate([t.x[:, 0] for t in draws]), np.arange(16384))
    for j in range(4):
        np.testing.assert_array_equal(supports[j][:, 0], np.arange(3072) + 4096 * j)
    q = graph.Request(20, 4096, (0,), 2, independent=False)
    with graph.fitted(q) as emit:
        emit()
        with pytest.raises(ValueError, match="draw limit"):
            emit()


def test_worker_rechecks_every_draw_and_releases_fit_after_failed_screen(
    graph: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Generator
    from contextlib import contextmanager

    plan = import_module("graph_supply.plan")
    reuse = import_module("graph_supply.reuse")
    calls: list[tuple[str, int]] = []
    first = plan.Match(0, "typed", 2, 4096, 1_000_000_004, "rare", "rare")

    @contextmanager
    def fitted(q: Any, **kw: Any) -> Generator[Any]:
        calls.append(("open", q.seed))

        def emit(*, screen: Any, stats: Any) -> Any:
            y = np.zeros(4096, np.int64)
            n = 100 + len(calls)
            y[:n] = 1
            x = np.broadcast_to(np.float32(n), (4096, 512))
            screen(x[:3072], y[:3072])
            return graph.Draw(x, y, q.levels, 3, 2)

        yield emit
        calls.append(("closed", q.seed))

    def screen(x: np.ndarray, y: np.ndarray, *a: Any, **kw: Any) -> None:
        calls.append(("screen", int(y.sum())))
        if int(y.sum()) == 103:
            raise graph.Refused("filter failure")

    def prepare(x: np.ndarray, y: np.ndarray, *a: Any) -> int:
        return int(y.sum())

    monkeypatch.setattr(graph, "fitted", fitted)
    monkeypatch.setattr(plan.source, "prepare", prepare)
    monkeypatch.setattr(plan.source, "screen", screen)
    worker = reuse.Producer()

    def sibling(part: int) -> Any:
        return plan.Sibling(
            part,
            first.group,
            2,
            4096,
            first.address + part,
            first.balance,
            first.eligible,
            origin=first.address,
            part=part,
        )

    table, stats = worker(first)
    assert table == 101
    assert stats["min_class"] == 101
    with pytest.raises(ValueError, match="continuation"):
        worker(sibling(2))
    table, stats = worker(sibling(1))
    assert table == 102
    assert stats["min_class"] == 102
    assert stats["categories"] == 0
    assert stats["part"] == 1
    assert stats["origin"] == first.address
    table, stats = worker(sibling(2))
    assert table is None
    assert stats["status"] == "refused"
    assert stats["reason"] == "filter failure"
    assert calls == [
        ("open", first.address),
        ("screen", 101),
        ("screen", 102),
        ("screen", 103),
        ("closed", first.address),
    ]
    with pytest.raises(ValueError, match="continuation"):
        worker(sibling(3))
    with pytest.raises(ValueError, match="continuation"):
        plan.produce(sibling(1))


def test_full_schedule_reserves_fresh_slots_for_siblings_and_audit_rejects_reuse(
    graph: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = import_module("graph_supply.stream")
    reuse = import_module("graph_supply.reuse")
    source = import_module("graph_supply.source")
    mix = import_module("graph_supply.strata")
    live = import_module("graph_supply.live_training")
    audit = import_module("graph_supply_audit.delivery")
    configuration = live.configuration("reuse4")
    assert configuration.repeat
    assert live.configuration("transfer-reuse4").repeat
    assert import_module("graph_supply.gpu_budget").maximum_usd("reuse4") < 2
    logs: list[dict[str, Any]] = []
    with pytest.raises(ValueError, match="matching"):
        stream.Live(4096, workers=4, offset=4, emit=logs.append, repeat=True)

    def fake(self: Any, job: Any) -> tuple[Any, dict[str, Any]]:
        result = dict(**vars(job), status="accepted", fit_rows=3072)
        dtype = np.int64 if job.classes else np.float32
        y = np.zeros(4096, dtype)
        if hasattr(job, "eligible"):
            if getattr(job, "part", 0) == 2 and job.origin % 5 == 1:
                return None, dict(result, status="refused", reason="deliberate")
            minority = (
                122
                if job.eligible == "rare" or job.eligible == "either" and job.balance == "rare"
                else 923
            )
            y[:minority] = 1
            result.update(min_class=minority, selected="rare" if minority == 122 else "other")
        x = np.broadcast_to(np.float32(0.1), (4096, 512))
        return source.Example(x, y[:3072], y[3072:], 0.0, 1.0), result

    monkeypatch.setattr(reuse.Producer, "__call__", fake)
    rows: list[dict[str, Any]] = []
    with stream.Live(
        4096,
        workers=4,
        offset=configuration.offset,
        emit=logs.append,
        matching=True,
        stratified=True,
        repeat=True,
        batch_size=1,
    ) as pool:
        pool.total = 200
        pool.limits = mix.quotas(200)
        for i in range(200):
            rows.extend(pool.batch(1, timeout=10, bank=i % 2).records)
        assert not any(pool.limits.values())
    assert len({r["slot"] for r in rows}) == 200
    jobs = [r for r in logs if r["section"] in ("attempt", "pending")]
    audit._match_plan(configuration, jobs)
    used = {r["address"] for r in rows}
    ledger = audit.origins(configuration, jobs, used)
    assert ledger["distinct_sources"] == len({r.get("origin", r["address"]) for r in rows})
    assert ledger["distinct_graphs"] == ledger["distinct_sources"] - 13
    assert ledger["reused"] == 200 - ledger["distinct_sources"] > 20
    assert ledger["max_uses"] == 4
    first = next(r for r in jobs if r.get("part") == 1)
    first["part"] = 0
    with pytest.raises(ValueError, match="continuation"):
        audit.origins(configuration, jobs, used)
    first["part"] = 1
    old_worker = first["worker"]
    first["worker"] = 97
    with pytest.raises(ValueError, match="worker"):
        audit.origins(configuration, jobs, used)
    first["worker"] = old_worker
    with pytest.raises(ValueError, match="parent"):
        audit.origins(configuration, jobs, used - {first["origin"]})
    with pytest.raises(ValueError, match="unexpected"):
        audit.origins(live.configuration("flex4"), jobs, used)


def test_repeat_can_continue_a_rare_draw_into_an_outstanding_spare_without_reusing_slots(
    graph: Any,
) -> None:
    from collections import Counter

    stream = import_module("graph_supply.stream")
    plan = import_module("graph_supply.plan")
    emit: list[dict[str, Any]] = []
    live = stream.Live(
        4096, workers=4, offset=30000, emit=emit.append, matching=True, stratified=True, repeat=True
    )
    live.total = live.next_slot = 200
    live.limits = Counter({("typed", 2, "rare"): 2})
    jobs: list[Any] = []
    live.conns[0] = SimpleNamespace(send=jobs.append)
    parent = dict(group="typed", classes=2, balance="rare", selected="rare", address=1000029000)
    live._start(0, prior=parent)
    first = jobs.pop()
    assert isinstance(first, plan.Sibling)
    assert first.slot >= 200
    assert first.origin == parent["address"]
    assert first.part == 1
    assert first.eligible == "rare"
    assert first.slot < live._issue().slot
    live._start(0, prior=dict(parent, part=3))
    assert not isinstance(jobs.pop(), plan.Sibling)


def test_refill_releases_an_obsolete_result_to_serve_the_remaining_quota(graph: Any) -> None:
    from collections import Counter

    stream = import_module("graph_supply.stream")
    emit: list[dict[str, Any]] = []
    live = stream.Live(
        4096, workers=4, offset=30000, emit=emit.append, matching=True, stratified=True, repeat=True
    )
    live.total = live.next_slot = 200
    live.limits = Counter({("typed", 2, "rare"): 1})
    events: list[Any] = []
    live.conns[0] = SimpleNamespace(send=events.append)
    live.ready[0] = dict(
        group="typed",
        classes=2,
        balance="other",
        selected="other",
        eligible="either",
        address=1000029000,
        slot=101,
        status="accepted",
    )
    live._refill()
    assert not live.ready
    assert events[0] is False
    assert events[1].balance == "rare"
    assert events[1].address > 1000029000
    assert emit == [dict(section="unused", rows=4096, slot=101, address=1000029000)]


def test_long_run_still_accounts_for_the_last_rare_slot_and_budget(graph: Any) -> None:
    live = import_module("graph_supply.live_training")
    transfer = import_module("graph_supply.transfer")
    budget = import_module("graph_supply.gpu_budget")
    assert transfer.followups("tail4") == ("transfer-tail4",)
    case = live.configuration("transfer-tail4")
    assert case.count == 3200
    assert case.target == 0.5
    assert case.repeat
    assert live.configuration("tail4").repeat
    assert budget.maximum_usd("tail4") < 2


def test_last_block_starts_slow_roles_early_without_replacing_skipped_slots(graph: Any) -> None:
    stream = import_module("graph_supply.stream")
    strata = import_module("graph_supply.strata")
    logs: list[dict[str, Any]] = []
    live = stream.Live(
        4096,
        workers=4,
        offset=30000,
        emit=logs.append,
        matching=True,
        stratified=True,
        repeat=True,
    )
    live.total = 400
    live.limits = strata.quotas(400)
    future = next(slot for slot in range(220, 400) if strata.role(slot)[:2] == ("typed", 2))
    live.reservations.held.add(future)
    jobs = [live._issue() for _ in range(399)]
    assert [j.slot for j in jobs[:200]] == list(range(200))
    assert {j.slot for j in jobs} == set(range(400)) - {future}
    assert [j.group in ("typed", "equal") for j in jobs[200:]] == [True] * 82 + [False] * 117
    assert len({j.address for j in jobs}) == 399


def test_corrected_distance_trials_cover_three_demand_levels(graph: Any) -> None:
    live = import_module("graph_supply.live_training")
    transfer = import_module("graph_supply.transfer")
    budget = import_module("graph_supply.gpu_budget")
    assert [
        live.configuration(n).target
        for phase in ("exact4", "rates4")
        for n in transfer.followups(phase)
    ] == [0.50, 0.30, 0.40]
    for phase in ("exact4", "rates4"):
        assert budget.maximum_usd(phase) < 2
        for n in (phase, *transfer.followups(phase)):
            c = live.configuration(n)
            assert c.repeat
            assert c.stratified
            assert c.matching
            assert c.workers == 62
