"""Synthetic-only tests for the actual producer and paced consumer."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def source(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.source")


def test_packed_rows_match_typed_model_without_query_labels(source: Any) -> None:
    rng = np.random.default_rng(59)
    x = rng.standard_normal((32, 8), dtype=np.float32)
    x[:, 0] = np.arange(32) % 3
    x[9, 0] = np.nan
    x[13, 3] = np.nan
    y = (np.arange(32) % 2).astype(np.int64)
    levels = (3,) + (0,) * 7
    packed = source.prepare(x, y, levels, 2, 24)
    assert packed.values.shape == (32, 8)
    assert packed.values.dtype == np.float32
    assert np.isfinite(packed.values).all()
    assert packed.values[9, 0] == packed.values[13, 3] == 0
    assert packed.values[0, 0] != packed.values[1, 0]
    np.testing.assert_array_equal(packed.support, y[:24])
    np.testing.assert_array_equal(packed.labels, y[24:])
    other = y.copy()
    other[24:] = 1 - y[24:]
    revised = source.prepare(x, other, levels, 2, 24)
    np.testing.assert_array_equal(packed.values, revised.values)
    np.testing.assert_array_equal(packed.support, revised.support)
    assert (packed.labels != revised.labels).all()


def test_oob_and_routing_never_fit_past_first_4096(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int, int, bool]] = []

    def oob(x: Any, y: Any, _classification: bool, *, fp32: bool) -> tuple[float, str]:
        calls.append(("oob", len(x), len(y), fp32))
        return 0.0, "accepted"

    def route(pair: Any, *, train: int, context: int, fp32: bool) -> tuple[int, float]:
        calls.append(("routing", train, context, fp32))
        assert len(pair[1][0]) == len(pair[1][1]) == context
        return 0, 0.1

    monkeypatch.setattr(source, "gate", oob)
    monkeypatch.setattr(source, "_signal", route)
    x = np.arange(60000 * 3, dtype=np.float32).reshape(60000, 3)
    y = (np.arange(60000) % 2).astype(np.int64)
    x[4096:] = np.nan
    source.screen(x, y, (0, 0, 0), 2, 48000, route=True, stats={})
    assert calls == [("oob", 4096, 4096, True), ("routing", 2048, 4096, True)]
    with pytest.raises(source.Refused, match="constant"):
        source.screen(x, np.zeros_like(y), (0, 0, 0), 2, 48000, route=False, stats={})

    def reject(*args: Any, **kwargs: Any) -> tuple[float, str]:
        return 0.25, "unpredictable"

    monkeypatch.setattr(source, "gate", reject)
    stats: dict[str, Any] = {}
    with pytest.raises(source.Refused, match="unpredictable"):
        source.screen(x, y, (0, 0, 0), 2, 48000, route=True, stats=stats)
    assert len(calls) == 2
    assert stats["oob"] == "unpredictable"
    assert "routing_rows" not in stats


def test_delivery_plan_locks_accepted_share_and_unique_attempts(source: Any) -> None:
    from collections import Counter

    m = import_module("graph_supply.plan")
    plan = m.Plan(4096, offset=0)
    requests = [plan.issue(i) for i in range(600)]
    assert Counter(q.group for q in requests) == {
        "typed": 210,
        "native": 117,
        "history": 117,
        "nine-wide": 117,
        "equal": 39,
    }
    assert sum(not q.classes for q in requests) == 201
    for i in range(0, 600, 200):
        assert sum(q.group == "equal" for q in requests[i : i + 200]) == 13
    again = [plan.issue(i) for i in range(600)]
    assert all(
        (a.group, a.classes) == (b.group, b.classes) for a, b in zip(requests, again, strict=True)
    )
    assert len({(q.group, q.address) for q in requests + again}) == 1200
    assert {q.address % 576 for q in requests + again if q.group == "equal"} == set(range(78))
    for height in (10000, 10240, 25000, 60000):
        tall = m.Plan(height, offset=500000)
        assert all(tall.issue(i).group != "equal" for i in range(400))
    with pytest.raises(ValueError, match="invalid delivery plan"):
        m.Plan(4095, offset=0)


def test_refused_proposal_has_visible_address_without_fallback(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = import_module("graph_supply.plan")
    plan = m.Plan(4096, offset=0)
    request = next(q for i in range(200) if (q := plan.issue(i)).group == "equal")

    def refuse(q: Any) -> None:
        raise source.Refused("synthetic refused")

    monkeypatch.setattr(m.equal, "raw", refuse)
    example, stats = m.produce(request)
    assert example is None
    assert stats["status"] == "refused"
    assert stats["reason"] == "synthetic refused"
    assert stats["address"] == request.address
    assert stats["family"]
    assert stats["group"] == "equal"
    assert stats["rows"] == 4096
    assert stats["wall"] > 0


def test_slot_ownership_and_loss_targets(source: Any) -> None:
    m = import_module("graph_supply.transport")
    n, f = 32, 8
    slots = m.Slots(2, n, f)

    def write(bank: int, i: int, classes: int, fill: int) -> None:
        dtype = np.int64 if classes else np.float32
        ex = source.Example(
            np.full((n, f), fill, np.float32),
            np.full(24, fill, dtype),
            np.full(8, fill + 1, dtype),
            float(-fill),
            2.0,
        )
        slots.write(bank, i, ex, classes)

    write(0, 0, 4, 2)
    write(0, 1, 2, 1)
    write(1, 0, 0, 0)
    with pytest.raises(ValueError, match="incompatible"):
        slots.view(0, [dict(classes=k) for k in (0, 4)])
    with pytest.raises(ValueError, match="bank"):
        slots.view(-1, [dict(classes=0)])
    cls = slots.view(0, [dict(classes=k) for k in (4, 2)])
    reg = slots.view(1, [dict(classes=0)])
    assert cls.values.shape == (2, n, f)
    assert reg.values.shape == (1, n, f)
    assert cls.support.dtype == cls.labels.dtype == np.int64
    assert reg.support.dtype == reg.labels.dtype == np.float32
    assert cls.support.shape == (2, 24)
    assert cls.labels.shape == (2, 8)
    np.testing.assert_array_equal(cls.values[:, 0, 0], [2.0, 1.0])
    np.testing.assert_array_equal(cls.labels[:, 0], [3, 2])
    np.testing.assert_array_equal(cls.support[:, 0], [2, 1])
    for a in (cls.values, cls.support, cls.labels, reg.values, reg.support, reg.labels):
        assert a.flags.c_contiguous
        assert np.shares_memory(a, np.frombuffer(slots.memory, np.uint8))
    assert not np.shares_memory(cls.values, reg.values)
    write(1, 0, 2, 4)
    assert np.all(cls.values[0] == 2)
    assert np.all(cls.labels[0] == 3)
    snapshot = cls.copy()
    assert snapshot.check(2, n, f) == pytest.approx((3 * n * f, 3 * 24, 5 * 8))
    snapshot.values[0, -1, -1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        snapshot.check(2, n, f)
    snapshot.values[0, -1, -1] = 2
    write(0, 0, 4, 5)
    assert np.all(cls.values[0] == 5)
    assert np.all(snapshot.values[0] == 2)
    slots.close()
    assert np.all(cls.values[0] == 5)


def test_server_retries_only_the_refused_role_and_measures_all_wait(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = import_module("graph_supply.stream")

    def fixture(job: Any) -> tuple[Any, dict[str, Any]]:
        if job.address == 1000000000:
            return None, dict(status="refused", reason="deliberate", **vars(job))
        dtype = np.int64 if job.classes else np.float32
        return source.Example(
            np.full((4096, 512), job.slot, np.float32),
            np.zeros(3072, dtype),
            np.ones(1024, dtype),
            1.0,
            1.0,
        ), dict(status="accepted", **vars(job))

    monkeypatch.setattr(m, "produce", fixture)
    records: list[dict[str, Any]] = []
    with m.Live(4096, workers=3, offset=0, emit=records.append) as live:
        cold = live.prime(2, timeout=12.0)
        assert cold > 0
        batch = live.batch(2, timeout=5.0)
        assert batch.values.shape == (2, 4096, 512)
        assert np.all(batch.labels == 1)
        assert len({r["slot"] for r in batch.records}) == 2
        result = m.clock(live, batch_size=2, count=4, mfu=1.0, timeout=12.0)
        assert result["count"] == 4
        assert result["wait_s"] > 0
        assert 0 < result["input_wait_s"] <= result["wait_s"] + 1e-6
        assert result["batches_staged"] == 2
        assert result["max_prefetch_batches"] == 1
        assert result["shared_bytes"] == 2 * 2 * 4096 * (4 * 512 + 8)
        assert result["received_tables"] == 4
        assert result["read_s"] > 0
        assert np.all(batch.labels == 1)
        assert result["copy_s"] > 0
        assert result["wait_s"] == pytest.approx(
            result["input_wait_s"] + result["timer_s"], abs=1e-5
        )
        assert result["wait_fraction"] == pytest.approx(result["wait_s"] / result["elapsed"])
        assert result["elapsed"] >= result["nominal_s"] + result["wait_s"] - 1e-6
    rejected = [r for r in records if r.get("status") == "refused"]
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "deliberate"
    assert any(
        r.get("slot") == 0 and r["status"] == "accepted" and r["group"] == rejected[0]["group"]
        for r in records
    )


@pytest.mark.parametrize("classes", [0, 2, 7])
def test_fast_alias_screen_matches_explicit_dictionary(source: Any, classes: int) -> None:
    ref = import_module("mixture367.context_screen")
    rng = np.random.default_rng(864)
    levels = (0, 7, 0, 0, 7)
    for i in range(10):
        y = (
            rng.integers(classes, size=523)
            if classes
            else rng.standard_normal(523, dtype=np.float32)
        )
        x = rng.standard_normal((523, len(levels)), dtype=np.float32)
        x[:, [1, 4]] = rng.integers(7, size=(523, 2))
        if i == 0:
            x[:, 0] = y
        if i == 1:
            x[:, 2] = 2 * y + 3
        if i == 2 and classes:
            x[:, 1] = classes - 1 - y
        if i == 3:
            x[:, 0] = -y
            x[44, 0] = np.nan
        if i == 4 and classes:
            x[:, 4] = y
        if i == 5:
            x[:] = np.nan
        if i == 6:
            y[:] = 1
        why = ref.screen(
            x,
            source._tags(x, levels),
            source._strings(7),
            y.tolist(),
            len(y),
            bool(classes),
            aliases=True,
        )
        assert source.alias(x, y, levels, classes) == why


def test_torch_allocation_failure_identifies_the_proposal(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = import_module("graph_supply.stream")

    def fail(job: Any) -> None:
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory: tried 4 bytes")

    monkeypatch.setattr(m, "produce", fail)
    records: list[dict[str, Any]] = []
    with m.Live(4096, workers=1, offset=0, emit=records.append) as live:
        live._pump(m.time.monotonic() + 10)
    failure = records[0]
    assert failure["status"] == "memory"
    assert failure["family"] == "graph_scm"
    assert failure["slot"] == 0
    assert "allocate memory" in failure["reason"]
    assert records[1]["slot"] == failure["slot"]
    assert records[1]["address"] != failure["address"]


def test_exact_delivery_accounts_for_each_accepted_source_and_task(source: Any) -> None:
    m = import_module("graph_supply.stream")
    quotas = m.quotas(800)
    assert sum(quotas.values()) == 800
    assert sum(v for (_, cls), v in quotas.items() if not cls) == 268
    assert sum(v for (g, _), v in quotas.items() if g == "equal") == 52
    assert sum(v for (g, _), v in quotas.items() if g == "typed") == 280
    with pytest.raises(ValueError, match="complete"):
        m.quotas(799)
    receipts: list[dict[str, Any]] = []
    live = m.Live(4096, workers=3, offset=0, emit=receipts.append)
    live.ready = {
        0: dict(classes=0, group="equal"),
        1: dict(classes=0, group="typed"),
        2: dict(classes=0, group="typed"),
    }
    quotas["equal", False] = 0
    assert live._choose(2, quotas) == [1, 2]
    quotas["typed", False] = 1
    assert live._choose(2, quotas) == []


def test_last_batch_requests_only_missing_quota(source: Any) -> None:
    m = import_module("graph_supply.stream")
    receipts: list[dict[str, Any]] = []
    live = m.Live(4096, workers=4, offset=0, emit=receipts.append)
    limits = m.quotas(800)
    for role in limits:
        limits[role] = 0
    limits["equal", True] = 3
    limits["typed", True] = 1
    live.next_slot = 800
    live.total = 800
    live.limits = limits
    slots = [live._issue() for _ in range(4)]
    assert len({q.slot for q in slots}) == 4
    assert all(q.slot >= 800 and q.classes for q in slots)
    assert all(q.group == "equal" for q in slots)
    limits["equal", True] = 0
    last = live._issue()
    assert last.group == "typed"
    assert last.classes
    limits["typed", True] = 0
    assert live._issue() is None


@pytest.mark.parametrize(
    ("target", "classes", "reason"),
    [
        ([0, 0, 0, 1, 0], 2, "constant_target"),
        ([1, 0, 0, 2, 1], 3, "missing_context_class"),
        ([1, 2, np.inf, 2, 1], 0, "nonfinite"),
    ],
)
def test_early_target_check_only_uses_capped_support(
    source: Any, target: list[float], classes: int, reason: str
) -> None:
    with pytest.raises(source.Refused, match=reason):
        source.check_target(np.asarray(target), classes, 3)
    source.check_target(np.array([1, 0, 1, np.nan]), 2, 3)
    source.check_target(np.array([1, 0, 1, np.nan]), 0, 3)
    y = np.zeros(60000, dtype=np.int64)
    y[4096:] = 1
    with pytest.raises(source.Refused, match="constant_target"):
        source.check_target(y, 2, 48000)


def test_full_window_cannot_change_mix_or_reuse_example_after_slow_worker(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import Counter

    m = import_module("graph_supply.stream")
    rows = 4096

    def draw(job: Any) -> tuple[Any, dict[str, Any]]:
        if job.group == "equal" and job.address < 3:
            return None, dict(status="refused", reason="deliberate", **vars(job))
        dtype = np.int64 if job.classes else np.float32
        payload = source.Example(
            np.broadcast_to(np.float32(job.slot), (rows, 512)),
            np.zeros(3072, dtype),
            np.ones(1024, dtype),
            0.0,
            1.0,
        )
        return payload, dict(status="accepted", family=job.group, **vars(job))

    def rate(*_args: Any) -> float:
        return 500.0

    monkeypatch.setattr(m, "produce", draw)
    monkeypatch.setattr(m, "tables_per_second", rate)
    receipts: list[dict[str, Any]] = []
    with m.Live(rows, workers=4, offset=0, emit=receipts.append, batch_size=1) as live:
        live.prime(1, timeout=8)
        row = m.clock(live, batch_size=1, count=200, mfu=0.5, timeout=30, exact=True)
    assert row["status"] == "complete"
    assert row["groups"] == {"typed": 70, "native": 39, "history": 39, "nine-wide": 39, "equal": 13}
    assert row["tasks"] == {"regression": 67, "classification": 133}
    slots = [r["slots"][0] for r in receipts if r["section"] == "batch"]
    assert len(set(slots)) == 200
    assert all(
        r["totals"][0] == r["slots"][0] * rows * 512 for r in receipts if r["section"] == "batch"
    )
    observed = [r for r in receipts if r["section"] == "attempt"]
    assert all(n == 1 for n in Counter(r["address"] for r in observed).values())
    assert sum(r["status"] == "refused" for r in observed) == 3


def test_tall_exact_delivery_holds_each_source_through_its_final_retry(source: Any) -> None:
    from collections import Counter

    stream = import_module("graph_supply.stream")
    plan = import_module("graph_supply.plan")
    for count in (32, 99, 120, 200, 300, 400):
        p = plan.Plan(60000, offset=120000)
        jobs = [p.issue(i) for i in range(count)]
        actual = stream.quotas(count, tall=True)
        assert actual == Counter((j.group, bool(j.classes)) for j in jobs)
        assert all(g != "equal" for g, _ in actual)
        rows: list[dict[str, Any]] = []
        live = stream.Live(60000, workers=4, offset=0, emit=rows.append)
        live.total = live.next_slot = count
        for group, cls in actual:
            live.limits = Counter({(group, cls): 1})
            job = live._issue()
            assert (job.group, bool(job.classes)) == (group, cls)
            assert job.slot >= count


def test_cold_fill_counts_only_compatible_batches_and_stops_at_two(source: Any) -> None:
    module = import_module("graph_supply.stream")
    receipts: list[dict[str, Any]] = []
    live = module.Live(4096, workers=6, batch_size=2, offset=0, emit=receipts.append)
    live.ready = {0: {"classes": 0}, 1: {"classes": 0}, 2: {"classes": 0}, 3: {"classes": 2}}
    assert live.compatible(2) == 1
    live.ready[4] = {"classes": 5}
    assert live.compatible(2) == 2
    assert live.prime(2, timeout=0.1, depth=2) >= 0
    with pytest.raises(ValueError, match="depth"):
        live.prime(2, timeout=0.1, depth=3)


def test_extreme_regression_targets_produce_an_explicit_filter_refusal(source: Any) -> None:
    graph = import_module("graph_supply.graph")
    rng = np.random.default_rng(998)
    x = rng.normal(size=(64, 8)).astype(np.float32)
    y = (rng.normal(size=64) * 1e22).astype(np.float32)
    stats: dict[str, Any] = {}
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(graph.Refused, match="filter error arithmetic overflow"),
    ):
        source.screen(x, y, (0,) * 8, 0, 48, route=False, stats=stats)
    assert "oob" not in stats
    assert stats["fit_rows"] == 48
