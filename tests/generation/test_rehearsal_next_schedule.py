"""Check the TabICLv2 schedule independently at each stage and apply it to a real window."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def schedule(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.schedule")


@pytest.mark.parametrize(
    ("stage", "updates", "warm", "peak", "clip"),
    [("A", 500000, 5000, 0.0008, 10), ("B", 40000, 400, 0.0001, 10), ("C", 10000, 100, 0.00002, 1)],
)
def test_reference_schedule_in_steps_or_tables(
    schedule: Any, stage: str, updates: int, warm: int, peak: float, clip: int
) -> None:
    assert schedule.CLIP[stage] == clip
    assert schedule.rate(stage, 0, updates) == 0
    assert schedule.rate(stage, warm // 2, updates) == pytest.approx(peak / 2)
    assert schedule.rate(stage, warm, updates) == peak
    assert schedule.rate(stage, (warm + updates) // 2, updates) == pytest.approx((peak + 1e-7) / 2)
    assert schedule.rate(stage, updates, updates) == pytest.approx(1e-7)
    for step in (1, warm, updates // 4, updates - 1):
        assert schedule.rate(stage, step, updates) == schedule.rate(stage, 64 * step, 64 * updates)


def test_next_run_does_not_relabel_the_old_rehearsal(schedule: Any) -> None:
    legacy = import_module("graph_supply.stability")
    assert legacy.STAGES["B"][1] == 0.000125
    assert legacy.STAGES["C"][1] == 0.000025
    assert schedule.PEAK["B"] < legacy.STAGES["B"][1]
    assert schedule.PEAK["C"] < legacy.STAGES["C"][1]
    for args in (("bad", 10, 100), ("C", -1, 10), ("A", 11, 10), ("B", 10, 0)):
        with pytest.raises(ValueError, match="clock"):
            schedule.rate(*args)


def test_updates_use_the_specialist_table_clock_and_restart_only_at_boundaries(
    schedule: Any,
) -> None:
    learner = import_module("graph_supply.learner")
    model = schedule.create("B", True, 200, device=torch.device("cpu"), profile="cpu")
    assert model.trainer.clip == 10
    assert model.target == 64
    batch = learner.Tensors(
        torch.rand(40, 8, 4),
        torch.arange(5).remainder(2).repeat(40, 1),
        torch.zeros(40, 3, dtype=torch.int64),
    )
    for size, steps in [(40, 0), (80, 1), (120, 1), (160, 2), (200, 3)]:
        row = model.add(batch, last=size == 200, table_goal=200)
        assert row["optimizer_step"] == steps
        if row["stepped"]:
            assert model.trainer.optimizer.param_groups[0]["lr"] == pytest.approx(
                schedule.rate("B", size, 200)
            )
    assert model.tables == 200
    successor = schedule.create(
        "C",
        True,
        400,
        device=torch.device("cpu"),
        profile="cpu",
        parent=model.trainer.net.state_dict(),
    )
    assert successor.step == 0
    assert successor.tables == 0
    assert successor.trainer.clip == 1
    assert not successor.trainer.optimizer.state
    for name, value in model.trainer.net.state_dict().items():
        assert torch.equal(value, successor.trainer.net.state_dict()[name])


def test_only_new_a_regression_damps_high_norm_steps(schedule: Any) -> None:
    for stage in "ABC":
        for classification in (True, False):
            w = schedule.create(
                stage, classification, 3000, device="cpu", profile="cpu", rising=True
            )
            opt = w.trainer.optimizer
            assert opt.identity == schedule.RISING_VERSION
            if stage == "A" and not classification:
                assert opt.peak == 8e-4
                # Independently compute the rate multiplier. Release it after 25%.
                for step, grad, factor in (
                    (30, 0.1, 1.0),
                    (300, 0.32, 0.25),
                    (525, 0.64, 0.25),
                    (750, 3.2, 1.0),
                    (3000, 1.0, 1.0),
                ):
                    w.prepare_step(step, grad)
                    expected = schedule.rate("A", step, 3000) * factor
                    assert opt.param_groups[0]["lr"] == pytest.approx(expected)
            else:
                assert opt.peak == schedule.PEAK[stage]
                for step in (10, 80, 540, 1000):
                    w.prepare_step(step, 3.0)
                    assert opt.param_groups[0]["lr"] == schedule.rate(stage, step, 3000)
    prior = schedule.create("A", False, 1000, device="cpu", profile="cpu")
    assert prior.trainer.optimizer.rates(10)["muon"] == 8e-4
    assert prior.trainer.optimizer.identity != schedule.RISING_VERSION


def test_damping_operates_on_the_step_after_the_unchanged_guard(
    schedule: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner = import_module("graph_supply.learner")
    model = schedule.create("A", False, 1000, device="cpu", profile="cpu", rising=True)
    opt = model.trainer.optimizer
    batch = learner.Tensors(torch.rand(5, 8, 4), torch.rand(5, 5), torch.rand(5, 3))
    p = next(model.trainer.net.parameters())

    def high_norm(*args: Any, **kwargs: Any) -> Any:
        return p.flatten()[0] * 0.64

    monkeypatch.setattr(model.trainer, "objective", high_norm)
    with torch.no_grad():
        p.flatten()[0].fill_(1)
    result = model.add(batch, last=True, table_goal=1000)
    assert result["grad_norm"] == pytest.approx(0.64)
    state = model.trainer.watch.channels["regression"]
    assert state["norm"] == pytest.approx(0.64)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0004 / 16)
    state.update(count=20, flags=[False, False, True, True], norm=0.1)
    before = p.detach().clone()
    with pytest.raises(schedule.stability.Stop, match="repeated regression"):
        model.add(batch, last=True, table_goal=1000)
    assert torch.equal(before, p)
    assert model.tables == 5


def test_damping_restores_once_per_step_and_has_no_uncheckpointed_history(schedule: Any) -> None:
    from copy import deepcopy

    learner = import_module("graph_supply.learner")
    first = schedule.create("A", False, 8000, device="cpu", profile="cpu", rising=True)
    resumed = schedule.create("A", False, 8000, device="cpu", profile="cpu", rising=True)
    batch = learner.Tensors(
        torch.arange(320).view(10, 8, 4).float() / 320, torch.ones(10, 5), torch.ones(10, 3)
    )
    row = first.add(batch, last=True, table_goal=8000)
    assert row["grad_norm"] > 0
    resumed.step, resumed.tables = first.step, first.tables
    resumed.trainer.net.load_state_dict(first.trainer.net.state_dict())
    resumed.trainer.optimizer.load_state_dict(deepcopy(first.trainer.optimizer.state_dict()))
    resumed.trainer.watch.channels = deepcopy(first.trainer.watch.channels)
    for window in (first, resumed):
        window.add(batch, last=True, table_goal=8000)
    for a, b in zip(first.trainer.net.parameters(), resumed.trainer.net.parameters(), strict=True):
        assert torch.equal(a, b)
    for norm in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="invalid regression"):
            schedule.damping(1, 8000, norm)
