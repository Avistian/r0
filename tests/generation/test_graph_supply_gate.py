"""Reproduce the two-minute lookup and fifteen-minute live test in one allocation."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.step_gate")


def test_fixed_bucket_lookup_includes_the_optimizer_and_respects_original_shapes(gate: Any) -> None:
    sizing = import_module("graph_supply.step_schedule")
    for rows, width, batch in (
        (1024, 64, 43),
        (4096, 256, 4),
        (4096, 512, 2),
        (10240, 512, 2),
        (25000, 512, 2),
        (60000, 512, 2),
    ):
        candidate = sizing.measured(rows, width)
        assert (candidate.rows, candidate.width, candidate.batch) == (rows, width, batch)
        assert 65 <= candidate.peak_gib <= 72
        assert candidate.options()["schedule"].checkpoint_first == (rows == 4096)
        assert candidate.recompute == (rows >= 10240)
        assert candidate.smaller().peak_gib < candidate.peak_gib
    assert sizing.measured(4095, 512) == sizing.select(4095, 512)
    with pytest.raises(ValueError, match="envelope"):
        sizing.measured(60001, 512)
    for n, f in ((4096, 256), (4096, 512)):
        plan = sizing.measured(n, f)
        assert plan.adjust(68.0) == plan
        assert plan.adjust(72.5) == sizing.select(n, f)
    assert sizing.select(4096, 512).batch == 1


def test_gate_allocations_and_complete_stage_quotas(gate: Any) -> None:
    budget = import_module("graph_supply.gpu_budget")
    feeder = import_module("graph_supply.step_feeder")
    config = budget.resources("gate")
    assert float(budget.maximum_usd("gate")) < 2
    assert config["max_containers"] == 1
    assert config["retries"] == 0
    assert config["cpu"] == (16, 16)
    assert config["memory"] == (32768, 32768)
    trials = feeder.cases("gate")
    assert [r.rows for r in trials] == [4096, 25000, 60000]
    assert [r.workers for r in trials] == [13, 12, 10]
    assert [r.batch for r in trials] == [2, 2, 2]
    assert [r.count for r in trials] == [400, 78, 30]
    assert all(r.batch == r.plan.batch for r in trials)
    assert all(n % r.batch == 0 for r in trials for n in feeder.heads(r).values())
    assert feeder.cases()[0].batch == 1
    assert feeder.cases()[0].plan.options()["schedule"].checkpoint_first is False
    assert trials[0].plan.options()["schedule"].checkpoint_first is True
    assert trials[0].batch * trials[0].target > 0
    assert feeder.gate(
        [dict(seconds=300, flops=1, mfu=0.30, wait_s=1.0, peak_gib=69.0) for _ in trials]
    )["passed"]


@pytest.mark.parametrize("classification", [True, False])
def test_restore_weights_moments_and_health_after_a_real_update(
    gate: Any, classification: bool
) -> None:
    stability = import_module("graph_supply.stability")
    learner = import_module("graph_supply.learner")
    model = stability.make(
        "A", classification, steps=10000, device=torch.device("cpu"), profile="cpu"
    )
    seed = torch.Generator().manual_seed(56)
    x = torch.randn(4, 64, 3, generator=seed)
    y = (
        torch.randint(0, 2, (4, 64), generator=seed)
        if classification
        else torch.randn(4, 64, generator=seed)
    )
    batch = learner.Tensors(x, y[:, :48], y[:, 48:])
    for i in (1, 2):
        model.update(batch, step=i)
    before = gate.identity(model)
    with gate.restore_after_sweep({classification: model}, report := []):
        model.update(batch, step=3)
        assert gate.identity(model) != before
    assert gate.identity(model) == before
    assert len(report) == 1
    assert report[0]["step"] == 2
    assert report[0]["cursor"] == 8
    assert report[0]["after"] == report[0]["before"] == before
    assert report[0]["classification"] == classification
    assert report[0]["saved_bytes"] > 0
    clean = model.update(batch, step=3)
    assert clean["count"] == 4


def test_sweep_uses_scheduled_forward_work_and_includes_elapsed_optimizer_time(gate: Any) -> None:
    sweep = import_module("graph_supply.step_sweep")
    demand = import_module("graph_supply.demand")
    sizing = import_module("graph_supply.step_schedule")
    plan = sizing.measured(4096, 512)

    def step(i: int, p: Any, classification: bool) -> dict[str, Any]:
        return dict(
            count=p.batch, loss=0.25, grad_norm=2.0, classification=classification, peak_gib=68.0
        )

    clock = iter((0.0, 60.0, 121.0))
    trace: list[dict[str, Any]] = []
    stats = sweep.measure(
        [(plan, True)], step, trace.append, clock=lambda: next(clock), scheduled=True
    )
    ops = demand.batch_forward_flops(4096, 512, 3072, True, 2, plan.options()["schedule"])
    assert stats["flops"] == 6 * ops
    assert stats["mfu"] == pytest.approx(6 * ops / (121 * demand.PEAK))
    assert trace[0]["checkpoint_first"] is True
    assert trace[-1]["step"] == 2


def test_audit_rejects_missing_or_unchanged_optimizer_proofs(gate: Any) -> None:
    audit = import_module("graph_supply_audit.gate")
    rows = [
        dict(
            classification=k,
            step=2,
            cursor=8,
            before="1" * 64,
            changed="3" * 64,
            after="1" * 64,
            sha256="2" * 64,
            saved_bytes=1,
        )
        for k in (True, False)
    ]
    assert audit.recovery({"gate-recovery": rows}) == rows
    for bad in (
        dict(after="4" * 64),
        dict(changed="1" * 64),
        dict(step=3),
        dict(classification=True),
    ):
        with pytest.raises(ValueError, match="restore"):
            audit.recovery({"gate-recovery": [rows[0], dict(rows[1], **bad)]})


def test_live_mfu_counts_projection_once_per_tile_not_per_table(gate: Any) -> None:
    feeder = import_module("graph_supply.step_feeder")
    learner = import_module("graph_supply.learner")
    demand = import_module("graph_supply.demand")
    for trial in feeder.cases("gate"):
        schedule = trial.plan.options()["schedule"]
        n = trial.rows
        receipts = [dict(classification=h, count=2) for h in (True, False)]
        stats = learner.rates(
            receipts, rows=n, features=512, elapsed=7, wait=0.3, pooled=True, schedule=schedule
        )
        actual = sum(
            3 * demand.batch_forward_flops(n, 512, demand.context_size(n), h, 2, schedule)
            for h in (True, False)
        )
        assert stats["flops"] == actual
        assert stats["mfu"] == pytest.approx(actual / (7 * 312e12))
        assert stats["wait_passed"]


@pytest.mark.parametrize("phase", ["gate", "feeder"])
def test_supervisor_opens_the_same_plans_it_asks_the_learner_to_consume(
    gate: Any,
    phase: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    feeder = import_module("graph_supply.step_feeder")
    seen: list[Any] = []

    def wait(*, timeout: int) -> int:
        return 0

    def no_notes(*args: object) -> list[object]:
        return []

    def launch(cmd: list[str], *, pass_fds: tuple[int, ...]) -> Any:
        assert cmd[4] == phase
        assert tuple(map(int, cmd[5:])) == pass_fds
        return nullcontext(SimpleNamespace(wait=wait, poll=lambda: 0))

    def record(case: Any, *args: Any) -> dict[str, Any]:
        seen.append(case)
        return dict(seconds=310.0, flops=100, wait_s=1.0, mfu=0.08, peak_gib=68.0)

    results: list[dict[str, Any]] = []
    monkeypatch.setattr(feeder.subprocess, "Popen", launch)
    monkeypatch.setattr(feeder.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(feeder.live_training, "_receive", no_notes)
    monkeypatch.setattr(feeder, "_stage", record)
    feeder.run(phase, results.append)
    assert seen == list(feeder.cases(phase))
    assert results[-1]["passed"] is False
