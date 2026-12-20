"""Confirm minority quotas on the 3,072 labeled rows, including spare requests."""

import csv
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def mix(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.strata")


def test_all_51_cells_match_frozen_stock_except_one_declared_rounding_transfer(mix: Any) -> None:
    stock = (
        Path(__file__).parents[2]
        / "docs/verification/issue367/tabicl/context-catalog/scale-stock.csv"
    )
    with stock.open() as f:
        required = Counter({(r["family"], r["task"]): int(r["first"]) for r in csv.DictReader(f)})
    required["history", "regression"] -= 1
    required["equal-weight", "regression"] += 1
    actual: Counter[tuple[str, str]] = Counter()
    for b in range(50):
        slots: list[tuple[str, int, str | None]] = [
            mix.role(i) for i in range(200 * b, 200 * b + 200)
        ]
        assert sum(g == "equal" for g, _, _ in slots) == 13
        assert sum(g == "typed" for g, _, _ in slots) == 70
        assert sum(g == "typed" and k == 2 for g, k, _ in slots) == 59
        assert sum(t == "rare" for _, _, t in slots) in (33, 34)
        for g, k, t in slots:
            group = {"equal": "equal-weight", "typed": "graphs"}.get(g, g)
            suffix = "regression" if not k else f"class_{k}"
            if group == "graphs" and k == 2:
                suffix = f"binary_{t}"
            actual[group, suffix] += 1
    assert len(actual) == 51
    assert actual == required
    assert [mix.role(i) for i in range(200)] == [mix.role(10000 + i) for i in range(200)]


@pytest.mark.parametrize(
    ("minority", "accepted"),
    [(31, None), (32, "rare"), (612, "rare"), (613, "other"), (1536, "other")],
)
def test_balance_is_context_only_and_refuses_too_few_examples(
    mix: Any, minority: int, accepted: str | None
) -> None:
    graph = import_module("graph_supply.graph")
    y = np.zeros(4096, np.int64)
    y[:minority] = 1
    for extra in (1, 0):
        y[3072:] = extra
        for expected in ("rare", "other"):
            if expected == accepted:
                assert mix.check(y, expected) == minority
            else:
                with pytest.raises(graph.Refused, match="minority"):
                    mix.check(y, expected)


def test_quota_competitors_cannot_replace_a_rare_binary_with_another_class_or_stratum(
    mix: Any,
) -> None:
    stream = import_module("graph_supply.stream")
    records: list[dict[str, Any]] = []
    live = stream.Live(4096, workers=4, offset=61200, emit=records.append, stratified=True)
    live.total = live.next_slot = 200
    live.limits = Counter({("typed", 2, "rare"): 1})
    retry = live._issue()
    assert retry.slot >= 200
    assert (retry.group, retry.classes, retry.balance) == ("typed", 2, "rare")
    again = live.plan.issue(retry.slot)
    assert again.address != retry.address
    assert again.balance == "rare"
    live.ready = {
        0: dict(group="typed", classes=2, balance="other"),
        1: dict(group="typed", classes=3),
        2: vars(retry),
    }
    assert live._choose(1, live.limits) == [2]
    with pytest.raises(ValueError, match="4096"):
        stream.Live(25000, workers=2, offset=0, emit=records.append, stratified=True)


def test_mismatched_target_gets_a_visible_early_refusal_before_screening(
    mix: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = import_module("graph_supply.plan")
    proposal = plan.Plan(4096, offset=61200, stratified=True)
    i = next(i for i in range(200) if mix.role(i)[2] == "rare")
    job = proposal.issue(i)

    def draw(q: Any, *, inspect_target: Any, **kwargs: Any) -> None:
        inspect_target(np.arange(3072, dtype=np.int64) % 2)
        pytest.fail("unexpectedly admitted the wrong minority count")

    monkeypatch.setattr(plan.graph, "draw", draw)
    table, stats = plan.produce(job)
    assert table is None
    assert stats["early_target"]
    assert stats["status"] == "refused"
    assert stats["balance"] == "rare"
    assert "minority" in stats["reason"]


def test_audit_checks_real_minority_counts_and_exact_class_slots(mix: Any) -> None:
    audit = import_module("graph_supply_audit.accelerator")
    live = import_module("graph_supply.live_training")
    gpu = import_module("graph_supply.gpu_budget")
    c = live.configuration("mixed4")
    assert c.workers + 2 <= 64
    assert c.pooled
    assert c.stratified
    assert float(gpu.maximum_usd("mixed4")) < 2
    rows: list[dict[str, Any]] = []
    for i in range(c.count):
        g, k, t = mix.role(i)
        rows.append(
            dict(
                group=g, classes=k, balance=t, min_class=120 if t == "rare" else 775, fit_rows=3072
            )
        )
    quota = audit.balance(c, rows)
    assert sum(quota.values()) == 200
    assert quota["typed", 2, "rare"] == 34
    rare = next(r for r in rows if r["balance"] == "rare")
    rare["min_class"] = 12
    with pytest.raises(ValueError, match="minority"):
        audit.balance(c, rows)
    rare["min_class"] = 615
    with pytest.raises(ValueError, match="minority"):
        audit.balance(c, rows)
    rare["min_class"] = 612
    other = next(r for r in rows if not r["balance"] and r["classes"] == 4)
    other["classes"] = 5
    with pytest.raises(ValueError, match="cell"):
        audit.balance(c, rows)


def test_full_200_training_slots_with_one_stratum_refused_then_reissued(
    mix: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = import_module("graph_supply.stream")
    source = import_module("graph_supply.source")
    audit = import_module("graph_supply_audit.accelerator")
    case = import_module("graph_supply.live_training").configuration("mixed4")

    def draw(q: Any) -> tuple[Any, dict[str, Any]]:
        if q.address == 1_000_025_000:
            return None, dict(**vars(q), status="refused", reason="deliberate")
        dtype = np.int64 if q.classes else np.float32
        count = 117 if getattr(q, "balance", None) == "rare" else 750
        x = np.broadcast_to(np.float32(0.5), (4096, 512))
        support = np.zeros(3072, dtype=dtype)
        if q.classes:
            support[:count] = 1
        table = source.Example(x, support, np.zeros(1024, dtype=dtype), 0.0, 1.0)
        return table, dict(**vars(q), status="accepted", min_class=count, fit_rows=3072)

    monkeypatch.setattr(stream, "produce", draw)
    receipts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    with stream.Live(
        4096, workers=4, offset=25000, emit=receipts.append, batch_size=1, stratified=True
    ) as pool:
        pool.total = 200
        pool.limits = mix.quotas(200)
        for i in range(200):
            rows.append(pool.batch(1, timeout=10, bank=i % 2).records[0])
        assert not any(pool.limits.values())
    assert len({r["address"] for r in rows}) == 200
    assert any(r["section"] == "attempt" and r["status"] == "refused" for r in receipts)
    assert audit.balance(case, rows) == mix.quotas(200)


def test_binary_matches_a_different_open_quota_without_changing_labels(
    mix: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = import_module("graph_supply.plan")
    proposal = plan.Plan(4096, offset=53100, stratified=True)
    job = proposal.issue(next(i for i in range(200) if mix.role(i)[2] == "other"))
    request = plan.Match(**vars(job), eligible="either")
    target = np.zeros(4096, np.int64)
    target[:120] = 1
    target[3072:] = 1

    def draw(q: Any, *, inspect_target: Any, screen: Any, **kwargs: Any) -> Any:
        inspect_target(target)
        x = np.empty((len(target), 512), np.float32)
        screen(x, target)
        return plan.graph.Draw(x, target, q.levels, 2, 0)

    checks: list[int] = []

    def screen(x: Any, y: Any, *args: Any, **kwargs: Any) -> None:
        checks.append(1)
        assert np.array_equal(y, target)

    def prepare(x: Any, y: Any, *args: Any) -> Any:
        return y

    monkeypatch.setattr(plan.graph, "draw", draw)
    monkeypatch.setattr(plan.source, "screen", screen)
    monkeypatch.setattr(plan.source, "prepare", prepare)
    result, row = plan.produce(request)
    assert np.array_equal(result, target)
    assert row["balance"] == "other"
    assert row["selected"] == "rare"
    assert row["min_class"] == 120
    assert row["status"] == "accepted"
    target[31:120] = 0
    assert plan.produce(request)[1]["reason"] == "minority below 32"
    assert len(checks) == 1


def test_flex_reassigns_only_to_open_balances_and_audits_every_delivery(
    mix: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = import_module("graph_supply.stream")
    source = import_module("graph_supply.source")
    audit = import_module("graph_supply_audit.accelerator")
    live = import_module("graph_supply.live_training")
    gpu = import_module("graph_supply.gpu_budget")
    c = live.configuration("flex4")
    assert c.matching
    assert c.stratified
    assert float(gpu.maximum_usd("flex4")) < 2
    assert live.configuration("transfer-flex4").matching
    receipts: list[dict[str, Any]] = []
    with pytest.raises(ValueError, match="stratified"):
        stream.Live(4096, workers=4, offset=25000, emit=receipts.append, matching=True)

    def fake(q: Any) -> tuple[Any, dict[str, Any]]:
        stats = dict(**vars(q), status="accepted", fit_rows=3072)
        dtype = np.int64 if q.classes else np.float32
        support = np.zeros(3072, dtype=dtype)
        if q.group == "typed" and q.classes == 2:
            if q.address % 7 == 0:
                return None, dict(stats, status="refused", reason="deliberate")
            minority = (
                113 if q.eligible == "rare" or q.eligible == "either" and q.address % 3 else 750
            )
            support[:minority] = 1
            stats.update(min_class=minority, selected="rare" if minority == 113 else "other")
        x = np.broadcast_to(np.float32(0.5), (4096, 512))
        return source.Example(x, support, np.zeros(1024, dtype=dtype), 0.0, 1.0), stats

    monkeypatch.setattr(stream, "produce", fake)
    rows: list[dict[str, Any]] = []
    with stream.Live(
        4096,
        workers=4,
        offset=c.offset,
        emit=receipts.append,
        batch_size=1,
        stratified=True,
        matching=True,
    ) as pool:
        pool.total = c.count
        pool.limits = mix.quotas(c.count)
        for i in range(c.count):
            batch = pool.batch(1, timeout=10, bank=i % 2)
            rows.extend(batch.records)
        assert not any(pool.limits.values())
    assert len({r["slot"] for r in rows}) == 200
    assert audit.balance(c, rows) == mix.quotas(200)
    jobs = [r for r in receipts if r["section"] in {"attempt", "pending"}]
    audit.delivery._match_plan(c, jobs)
    swapped = next(r for r in rows if r.get("balance") == "other" and r["selected"] == "rare")
    assert swapped["eligible"] == "either"
    swapped["selected"] = "other"
    with pytest.raises(ValueError, match="minority"):
        audit.balance(c, rows)
    swapped["selected"] = "rare"
    swapped["eligible"] = "other"
    with pytest.raises(ValueError, match="eligibility"):
        audit.balance(c, rows)


def test_matching_reserves_ordinary_slots_until_failure_or_matching_success(mix: Any) -> None:
    matching = mix.Matching()

    def request(balance: str, *, fresh: bool = True, end: bool = False) -> str:
        return matching.request(balance, fresh=fresh, end=end, limits=None)

    assert request("other") == "either"
    assert request("rare") == "rare"
    matching.resolve(dict(eligible="either", status="refused"))
    assert request("other", fresh=False) == "either"
    matching.resolve(dict(eligible="either", status="accepted", selected="rare"))
    assert request("rare") == "either"
    matching.resolve(dict(eligible="either", status="accepted", selected="other"))
    assert request("rare") == "rare"
    assert request("rare", end=True) == "either"
