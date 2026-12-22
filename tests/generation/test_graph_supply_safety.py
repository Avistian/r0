"""Synthetic stage controls reject broken resumes, nonfinite updates and forgetting."""

import dataclasses
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch


@pytest.fixture
def risk(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.stability")


def test_separate_task_windows_flag_a_spike_without_letting_it_set_the_baseline(risk: Any) -> None:
    watch = risk.Watch()
    for _ in range(100):
        watch.observe(True, loss=2.0, norm=3.0)
        watch.observe(False, loss=0.2, norm=0.1)
    assert watch.observe(False, loss=0.45, norm=0.1)["loss_spike"]
    assert watch.observe(False, loss=0.2, norm=0.6)["gradient_spike"]
    assert not watch.observe(True, loss=1.0, norm=3.0)["loss_spike"]
    with pytest.raises(risk.Stop, match="repeated"):
        watch.observe(False, loss=0.2, norm=0.6)
    with pytest.raises(risk.Stop, match="halted"):
        watch.observe(True, loss=0.1, norm=0.2)


@pytest.mark.parametrize("stage", ["A", "B", "C"])
def test_nonfinite_loss_or_gradient_is_fatal_on_every_stage_and_before_update(
    risk: Any, stage: str
) -> None:
    for loss, norm in [(float("nan"), 1.0), (1.0, float("inf")), (-1.0, 1.0)]:
        watch = risk.Watch()
        with pytest.raises(risk.Stop, match="invalid"):
            watch.observe(True, loss=loss, norm=norm)
    runner = risk.make(stage, True, steps=300, device=torch.device("cpu"), profile="cpu")
    assert runner.clip == (1.0 if stage == "C" else 10.0)
    assert runner.optimizer.peak == {"A": 1e-3, "B": 1.25e-4, "C": 2.5e-5}[stage]
    runner.optimizer.prepare(3)
    peak = runner.optimizer.param_groups[0]["lr"]
    runner.optimizer.prepare(220)
    assert runner.optimizer.param_groups[0]["lr"] < peak


def test_gate_names_recovery_and_mfu_as_unmet_and_catches_forgetting(risk: Any) -> None:
    ok = risk.Evidence(
        wait=0.02,
        compute_mfu=0.34,
        peak_gib=68.0,
        short_wait=0.03,
        resume_ok=True,
        cost=64.0,
        remaining=100.0,
        parity=True,
        baseline={"classification": 0.5, "regression": 0.45},
        current={"classification": 0.501, "regression": 0.46},
        long_gain=0.02,
    )
    assert not risk.blockers("C", ok)
    problem = dataclasses.replace(
        ok,
        resume_ok=False,
        compute_mfu=0.299,
        wait=0.05,
        long_gain=0.009,
        current={"classification": 0.69, "regression": 0.429},
    )
    assert set(risk.blockers("C", problem)) == {
        "restart",
        "learner_wait",
        "compute_mfu",
        "long_gain",
        "regression_retention",
    }
    with pytest.raises(ValueError, match="invalid"):
        risk.blockers("B", dataclasses.replace(ok, compute_mfu=float("nan")))


def test_same_stage_restarts_exactly_and_next_stage_starts_fresh(risk: Any, tmp_path: Path) -> None:
    check = import_module("graph_supply_audit.recovery")
    receipt = check.demonstrate(tmp_path, stage="A", steps=8, split=4)
    assert receipt["matched_updates"] == 4
    assert receipt["matched_tables"] == 8
    assert receipt["matched_weights"]
    assert receipt["max_relative_loss_gap"] == 0
    assert receipt["fresh_next_stage"]
    assert receipt["independent_states"]


def test_corrupt_state_and_another_stage_or_input_plan_are_refused(
    risk: Any, tmp_path: Path
) -> None:
    ck = import_module("graph_supply.stage_checkpoint")
    model = risk.make("B", True, device=torch.device("cpu"), profile="cpu", steps=200)
    plan = dict(stage="B", version="v7", seed=37, offset=300, steps=200)
    watch = risk.Watch()
    ck.save(tmp_path, model, watch, plan, step=0, cursor=0)
    for wrong in (dict(plan, stage="A"), dict(plan, seed=39), dict(plan, version="v8")):
        with pytest.raises(ValueError, match="identity"):
            ck.resume(tmp_path, model, wrong)
    target = ck.latest(tmp_path)[0]
    target.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        ck.resume(tmp_path, model, plan)


def test_stage_loop_checkpoint_time_stop_signal_and_fixed_reference(
    risk: Any, tmp_path: Path
) -> None:
    ck = import_module("graph_supply.stage_checkpoint")
    recovery = import_module("graph_supply_audit.recovery")
    device = torch.device("cpu")
    model = risk.make("A", True, device=device, profile="cpu", steps=4)
    plan = dict(stage="A", version="v7", seed=37, offset=300, steps=4)
    results: list[int] = []

    def validate(step: int) -> dict[str, float]:
        results.append(step)
        return {"binary": 0.56 if step < 4 else 0.49, "multiclass": 0.5}

    now = [0.0]
    control = ck.Session(tmp_path, model, plan, validate, clock=lambda: now[0])
    assert results == [0]
    batch, _ = recovery.episode(0)
    control.train(batch)
    assert ck.latest(tmp_path)[1]["step"] == 0
    now[0] = 1800
    control.train(batch)
    assert ck.latest(tmp_path)[1]["step"] == 2
    assert ck.latest(tmp_path, previous=True)[1]["step"] == 0
    (tmp_path / "STOP").touch()
    with pytest.raises(risk.Stop, match="operator"):
        control.train(batch)
    assert control.step == 2
    (tmp_path / "STOP").unlink()
    second = ck.Session(
        tmp_path,
        risk.make("A", True, device=device, profile="cpu", steps=4),
        plan,
        validate,
        clock=lambda: now[0],
        resume_run=True,
    )
    assert second.step == 2
    second.train(batch)
    with pytest.raises(risk.Stop, match="retention"):
        second.train(batch)
    assert results == [0, 4]
    assert ck.latest(tmp_path)[1]["step"] == 2
    assert (tmp_path / "events.jsonl").read_text().count('"section": "validation"') == 2


def test_alarm_halts_before_the_optimizer_can_change_the_weights(risk: Any) -> None:
    model = risk.make("C", True, device=torch.device("cpu"), profile="cpu", steps=4)
    recovery = import_module("graph_supply_audit.recovery")
    for _ in range(20):
        model.watch.observe(True, loss=0.001, norm=0.001)
    for _ in range(2):
        model.watch.observe(True, loss=2.0, norm=4.0)
    baseline = [p.detach().clone() for p in model.net.parameters()]
    with pytest.raises(risk.Stop, match="repeated"):
        model.update(recovery.episode(0)[0], step=1)
    assert all(torch.equal(p, x) for p, x in zip(model.net.parameters(), baseline, strict=True))
    assert not model.optimizer.state


def test_first_twenty_clean_updates_calibrate_the_alarm_without_a_first_batch_anchor(
    risk: Any,
) -> None:
    watch = risk.Watch()
    norms = [0.01] + [1.0] * 19
    for v in norms:
        watch.observe(False, loss=v / 2, norm=v)
    stats = watch.channels["regression"]
    assert stats["norm"] == pytest.approx(sum(norms) / len(norms))
    assert stats["loss"] == pytest.approx(sum(norms) / len(norms) / 2)
    assert not watch.observe(False, loss=0.5, norm=3.0)["gradient_spike"]
    base = sum(norms) / len(norms)
    expected = base + (3 - base) * 2 / 101
    assert stats["norm"] == pytest.approx(expected)
    # A true burst still trips the same guard before the third update.
    for _ in range(2):
        assert watch.observe(False, loss=0.5, norm=5.1 * expected)["gradient_spike"]
    with pytest.raises(risk.Stop, match="repeated regression"):
        watch.observe(False, loss=0.5, norm=5.1 * expected)


def test_large_first_loss_does_not_hide_three_later_spikes(risk: Any) -> None:
    watch = risk.Watch()
    for i in range(20):
        watch.observe(True, loss=10.0 if i == 0 else 1.0, norm=1.0)
    for _ in range(2):
        assert watch.observe(True, loss=3.0, norm=1.0)["loss_spike"]
    with pytest.raises(risk.Stop, match="repeated classification"):
        watch.observe(True, loss=3.0, norm=1.0)


def test_audit_head_specific_gradient_windows_and_stop_before_third_spike(
    risk: Any,
) -> None:
    audit = import_module("graph_supply_audit.alarms")
    rows: list[dict[str, Any]] = []
    for i in range(24):
        for label in (True, False):
            rows.append(
                dict(
                    section="update",
                    classification=label,
                    loss=0.1,
                    count=2,
                    window=2,
                    stepped=False,
                    optimizer_step=i,
                    grad_norm=None,
                )
            )
            rows.append(
                dict(
                    section="update",
                    classification=label,
                    loss=0.7,
                    count=4,
                    window=6,
                    stepped=True,
                    optimizer_step=i + 1,
                    grad_norm=1.0 if label or i < 20 else 6.0,
                )
            )
    out = audit.replay(rows, "trial")
    assert out[0]["loss"] == pytest.approx(0.5)
    assert len(out) == 46
    assert out[-1]["halt"]
    assert out[-1]["head"] == "regression"
    rows[3]["optimizer_step"] = 9
    with pytest.raises(ValueError, match="clock"):
        audit.replay(rows, "trial")


def test_resume_previous_keeps_the_last_good_checkpoint_after_the_next_save(
    tmp_path: Path, risk: Any
) -> None:
    ck = import_module("graph_supply.stage_checkpoint")
    recovery = import_module("graph_supply_audit.recovery")
    plan = dict(stage="B", version="v7", seed=37, offset=300, steps=4)

    def model() -> Any:
        return risk.make("B", True, device=torch.device("cpu"), profile="cpu", steps=4)

    def validate(step: int) -> dict[str, float]:
        return {"held_out": 0.55}

    now = [0.0]
    control = ck.Session(tmp_path, model(), plan, validate, clock=lambda: now[0])
    batch, _ = recovery.episode(0)
    now[0] = 1800
    control.train(batch)
    # A previous read cannot overtake the current generation or silently
    # select a different plan after the index changes.
    stale = model()
    assert ck.resume(tmp_path, stale, plan, previous=True) == (0, 0)
    with pytest.raises(ValueError, match="progress"):
        ck.save(tmp_path, stale, stale.watch, plan, step=1, cursor=2)
    now[0] += 1800
    control.train(batch)
    with pytest.raises(ValueError, match="changed"):
        ck.save(tmp_path, stale, stale.watch, plan, step=3, cursor=6)
    latest = ck.latest(tmp_path)[0]
    latest.unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        ck.Session(tmp_path, model(), plan, validate, resume_run=True)
    again = ck.Session(
        tmp_path, model(), plan, validate, resume_run=True, previous=True, clock=lambda: now[0]
    )
    assert (again.step, again.cursor) == (1, 2)
    now[0] += 1800
    again.train(batch)
    assert ck.latest(tmp_path)[1]["step"] == 2
    assert ck.latest(tmp_path, previous=True)[1]["step"] == 1
    assert '"previous": true' in (tmp_path / "events.jsonl").read_text()
    torch.testing.assert_close(
        control.model.net.state_dict(), again.model.net.state_dict(), rtol=0, atol=0
    )


def test_stopped_update_records_both_readings_and_both_limits(risk: Any) -> None:
    w = risk.Watch()
    for _ in range(20):
        w.observe(False, loss=0.25, norm=0.125)
    for n in (1.7, 0.125, 1.8):
        w.observe(False, loss=0.25, norm=n)
    with pytest.raises(risk.Stop, match="repeated regression") as err:
        w.observe(False, loss=0.25, norm=1.5)
    assert w.halted
    assert "loss=0.25 loss_limit=0.5 norm=1.5 norm_limit=0.625" in str(err.value)
    assert "step=24" in str(err.value)
