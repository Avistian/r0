"""Future table-clock training can merge a short final optimizer update without reordering."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return SimpleNamespace(
        schedule=import_module("rehearsal.next_run.schedule"),
        inventory=import_module("graph_supply.session_inventory"),
        checkpoint=import_module("graph_supply.stage_checkpoint"),
    )


def plan(modules: Any, stage: str = "A") -> Any:
    return modules.inventory.Inventory(
        [
            dict(
                stage=stage, index=i, first=i * 200, tables=200, seed=201 + i, shape_sha256="b" * 64
            )
            for i in range(2)
        ]
    )


def engine(modules: Any, spec: Any, head: bool, **kwargs: Any) -> Any:
    return modules.schedule.create(
        spec.first.stage, head, spec.goal(head), device="cpu", profile="cpu", rising=True, **kwargs
    )


def block(count: int, slope: float = 1.0) -> Any:
    return SimpleNamespace(values=range(count), slope=slope, classification=False)


def test_merge_four_regression_examples_before_averaging_and_clipping(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    inv = plan(modules)
    assert inv.goal(False) == 136
    w = engine(modules, inv, False, inventory=inv)
    p = next(w.trainer.net.parameters())
    initial = p.detach().clone()

    def objective(batch: SimpleNamespace) -> torch.Tensor:
        return 1 + (p - initial).flatten()[0] * batch.slope

    monkeypatch.setattr(w.trainer, "objective", objective)
    for n in (33, 31):
        r = w.add(block(n), last=False, table_goal=136)
        assert not r["stepped"]
        assert w.tables == 0
        assert w.step == 0
        assert torch.equal(p, initial)
    assert w.pending == w.trainer.pending == 64
    r = w.add(block(4, 3.0), last=True, table_goal=136)
    assert r["window"] == 68
    assert r["grad_norm"] == pytest.approx((64 + 12) / 68)
    assert w.step == 1
    assert w.tables == 68
    assert w.pending == 0
    assert w.trainer.optimizer.param_groups[0]["lr"] == modules.schedule.rate("A", 68, 136)
    assert w.trainer.watch.channels["regression"]["count"] == 1
    assert w.trainer.watch.channels["regression"]["loss"] == pytest.approx(1)
    assert w.add(block(68), last=True, table_goal=136)["stepped"]
    assert w.tables == 136
    assert w.step == 2
    assert w.pending == 0
    assert w.trainer.optimizer.param_groups[0]["lr"] == modules.schedule.FLOOR


@pytest.mark.parametrize("stage", ["A", "B", "C"])
@pytest.mark.parametrize("head", [False, True])
def test_flush_exact_target_and_check_every_specialist_boundary(
    modules: Any, stage: str, head: bool
) -> None:
    inv = plan(modules, stage)
    w = engine(modules, inv, head, inventory=inv)
    total = inv.goal(head)
    size = total // 2
    for start in (0, size):
        w.tables = start
        assert w.step_due(size, True)
        assert w.step_due(size - 64, False) is head
        assert not w.step_due(size - 63, False)
        assert not w.step_due(1, False)
        with pytest.raises(ValueError, match="boundary"):
            w.add(block(size), last=False, table_goal=total)
        with pytest.raises(ValueError, match="boundary"):
            w.add(block(size - 1), last=True, table_goal=total)
        assert not w.pending
        assert not w.trainer.pending


def test_resume_reproduces_both_heads_and_rejects_the_legacy_plan(
    modules: Any, tmp_path: Path
) -> None:
    inv = plan(modules)
    new = {head: engine(modules, inv, head, inventory=inv) for head in (True, False)}
    legacy = {head: engine(modules, inv, head) for head in (True, False)}
    assert legacy[False].step_due(64, False)
    assert not new[False].step_due(64, False)
    plans = {
        h: inv.bind(
            dict(
                stage="A",
                steps=inv.goal(h),
                seed=201,
                offset=inv.first.case().offset,
                version="test",
            )
        )
        for h in new
    }

    def train_one_window(pair: dict[bool, Any]) -> None:
        rng = torch.Generator().manual_seed(751)
        for key, w in pair.items():
            n = inv.goal(key) // 2
            for count, last in ((n - 4, False), (4, True)):
                y = torch.arange(8).remainder(2).repeat(count, 1)
                if not key:
                    y = y.float()
                data = modules.schedule.learner.Tensors(
                    torch.rand(count, 8, 4, generator=rng), y[:, :5], y[:, 5:]
                )
                assert w.add(data, last=last, table_goal=inv.goal(key))["stepped"] == last

    train_one_window(new)
    modules.checkpoint.save_pair(tmp_path, new, plans)
    with pytest.raises(ValueError, match="identity"):
        modules.checkpoint.resume_pair(tmp_path, legacy, plans)
    restored = {head: engine(modules, inv, head, inventory=inv) for head in (True, False)}
    assert modules.checkpoint.resume_pair(tmp_path, restored, plans) == 200
    train_one_window(restored)
    train_one_window(new)
    for head, trained in new.items():
        w = restored[head]
        assert w.step == trained.step == 2
        assert w.tables == inv.goal(head)
        assert w.trainer.watch.channels == trained.trainer.watch.channels
        for key, value in trained.trainer.net.state_dict().items():
            assert torch.equal(value, w.trainer.net.state_dict()[key])


def test_wrong_inventory_is_rejected_before_learning(modules: Any) -> None:
    inv = plan(modules)
    for override in (dict(stage="B", budget=136), dict(stage="A", budget=135)):
        with pytest.raises(ValueError, match="inventory"):
            modules.schedule.create(
                classification=False, inventory=inv, profile="cpu", device="cpu", **override
            )
