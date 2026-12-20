"""An interruption must never mix optimizer states from two generation windows."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch


@pytest.fixture
def pair(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.stage_checkpoint")


def new(pair: Any) -> tuple[dict[bool, Any], dict[bool, dict[str, Any]]]:
    w: dict[bool, Any] = {}
    plans: dict[bool, dict[str, Any]] = {}
    for head, steps in ((True, 8), (False, 4)):
        t = pair.stability.make("A", head, steps=steps, profile="cpu", device=torch.device("cpu"))
        w[head] = pair.stability.learner.Window(t, initial=0, target=3)
        plans[head] = dict(stage="A", version="v7", seed=912, offset=0, steps=steps)
    return w, plans


def advance(w: dict[bool, Any], i: int) -> None:
    episode = import_module("graph_supply_audit.recovery").episode
    for j in range(3):
        w[True].add(episode(i * 4 + j)[0], last=j == 2)
    r = episode(i * 4 + 3)[0]
    y = r.values[..., 0] + r.values[..., 1]
    w[False].add(type(r)(r.values, y[:, :14], y[:, 14:]), last=True)


def test_resume_carries_both_specialists_and_independent_step_clocks(
    tmp_path: Path, pair: Any
) -> None:
    w, plans = new(pair)
    advance(w, 0)
    first = pair.save_pair(tmp_path, w, plans)
    assert first["cursor"] == 8
    restored, _ = new(pair)
    assert pair.resume_pair(tmp_path, restored, plans) == 8
    assert (restored[True].step, restored[False].step) == (2, 1)
    advance(w, 1)
    advance(restored, 1)
    for k in w:
        torch.testing.assert_close(
            w[k].trainer.net.state_dict(), restored[k].trainer.net.state_dict(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            w[k].trainer.optimizer.state_dict(),
            restored[k].trainer.optimizer.state_dict(),
            rtol=0,
            atol=0,
        )
        assert w[k].trainer.watch.channels == restored[k].trainer.watch.channels
    assert pair.save_pair(tmp_path, restored, plans)["cursor"] == 16
    assert pair.latest(tmp_path, previous=True)[1] == first
    with pytest.raises(ValueError, match="progress"):
        pair.save_pair(tmp_path, w, plans)
    target = pair.latest(tmp_path)[0]
    target.write_bytes(b"interrupted write")
    with pytest.raises(ValueError, match="digest"):
        pair.resume_pair(tmp_path, new(pair)[0], plans)
    assert pair.resume_pair(tmp_path, new(pair)[0], plans, previous=True) == 8

    # A previous checkpoint must be usable as the parent of the next save.
    replacement, _ = new(pair)
    old_index = (tmp_path / "latest.json").read_bytes()
    assert pair.resume_pair(tmp_path, replacement, plans, previous=True) == 8
    assert (tmp_path / "latest.json").read_bytes() == old_index
    advance(replacement, 1)
    with pytest.raises(ValueError, match="digest"):
        pair.save_pair(tmp_path, w, plans)
    new_entry = pair.save_pair(tmp_path, replacement, plans)
    assert new_entry["cursor"] == 16
    assert target.read_bytes() == b"interrupted write"
    assert pair.latest(tmp_path, previous=True)[1] == first
    next_run, _ = new(pair)
    assert pair.resume_pair(tmp_path, next_run, plans) == 16
    for head in w:
        torch.testing.assert_close(
            w[head].trainer.net.state_dict(),
            next_run[head].trainer.net.state_dict(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            w[head].trainer.optimizer.state_dict(),
            next_run[head].trainer.optimizer.state_dict(),
            rtol=0,
            atol=0,
        )
    advance(replacement, 2)
    assert pair.save_pair(tmp_path, replacement, plans)["cursor"] == 24
    assert pair.latest(tmp_path, previous=True)[1] == new_entry


def test_reject_incomplete_or_misaligned_specialists(tmp_path: Path, pair: Any) -> None:
    w, plans = new(pair)
    advance(w, 0)
    wrong = {**plans, False: dict(plans[False], seed=0)}
    with pytest.raises(ValueError, match="plan"):
        pair.save_pair(tmp_path, w, wrong)
    with pytest.raises(ValueError, match="specialist"):
        pair.save_pair(tmp_path, {True: w[False], False: w[True]}, plans)
    w[True].pending = 1
    with pytest.raises(ValueError, match="pending"):
        pair.save_pair(tmp_path, w, plans)
    assert not (tmp_path / "latest.json").exists()
    w[True].pending = 0
    pair.save_pair(tmp_path, w, plans)
    with pytest.raises(ValueError, match="identity"):
        pair.resume_pair(tmp_path, new(pair)[0], {k: dict(p, offset=200) for k, p in plans.items()})
    with pytest.raises(ValueError, match="fresh"):
        pair.resume_pair(tmp_path, w, plans)


def test_an_interrupted_source_stage_must_finish_before_promoting(
    tmp_path: Path, pair: Any
) -> None:
    w, plans = new(pair)
    advance(w, 0)
    a = w[True].trainer
    entry = pair.save(tmp_path, a, a.watch, plans[True], step=2, cursor=6)
    b = pair.stability.make("B", True, steps=5, profile="cpu", device=torch.device("cpu"))
    with pytest.raises(ValueError, match="stage transition"):
        pair.advance(tmp_path, b, source_digest=entry["sha256"], evidence=None)


def test_only_finished_pairs_move_both_weights_into_fresh_optimizers(
    tmp_path: Path, pair: Any
) -> None:
    risk = pair.stability
    state = {"classification": 0.55, "regression": 0.51}
    good = risk.Evidence(0.01, 0.31, 70.0, 0.01, True, 1.0, 2.0, True, state, state, 0.05)
    incomplete, plans = new(pair)
    advance(incomplete, 0)
    entry = pair.save_pair(tmp_path, incomplete, plans)
    next_pair = {
        h: risk.learner.Window(
            risk.make("B", h, steps=4, profile="cpu", device=torch.device("cpu")),
            initial=0,
            target=3,
        )
        for h in (True, False)
    }
    with pytest.raises(ValueError, match="unfinished"):
        pair.advance_pair(tmp_path, next_pair, source_digest=entry["sha256"], evidence=good)
    for i in range(1, 4):
        advance(incomplete, i)
    final = pair.save_pair(tmp_path, incomplete, plans)
    with pytest.raises(ValueError, match="identity"):
        pair.advance_pair(tmp_path, next_pair, source_digest=entry["sha256"], evidence=good)
    with pytest.raises(risk.Stop, match="compute_mfu"):
        pair.advance_pair(
            tmp_path,
            next_pair,
            source_digest=final["sha256"],
            evidence=replace(good, compute_mfu=0.0956),
        )
    pair.advance_pair(tmp_path, next_pair, source_digest=final["sha256"], evidence=good)
    for head, t in next_pair.items():
        assert t.step == 0
        assert t.tables == 0
        assert not t.trainer.optimizer.state
        torch.testing.assert_close(
            t.trainer.net.state_dict(), incomplete[head].trainer.net.state_dict(), rtol=0, atol=0
        )


def train_pair(session: Any, i: int) -> None:
    episode = import_module("graph_supply_audit.recovery").episode
    for j in range(3):
        session.add(episode(i * 4 + j)[0], last=j == 2)
    r = episode(i * 4 + 3)[0]
    y = r.values[..., 0] + r.values[..., 1]
    session.add(type(r)(r.values, y[:, :14], y[:, 14:]), last=True)
    session.boundary((i + 1) * 8)


def test_paired_validation_preserves_both_baselines_over_a_restore(
    pair: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = import_module("graph_supply.paired_session").Session
    monkeypatch.setattr(pair.stability, "VALIDATE_STEPS", 3)
    calls: list[tuple[bool, int]] = []

    def assess(engine: Any, step: int) -> dict[str, float]:
        assert not engine.net.training
        assert not torch.is_grad_enabled()
        calls.append((engine.classification, step))
        return {"frozen": 0.83 if engine.classification else 0.6}

    w, plans = new(pair)
    run = session(tmp_path, w, plans, assess, panel="cpu-panel-v1")
    assert calls == [(True, 0), (False, 0)]
    assert pair.latest(tmp_path)[1]["cursor"] == 0
    assert all(v.trainer.net.training for v in w.values())
    train_pair(run, 0)
    train_pair(run, 1)
    assert calls == [(True, 0), (False, 0), (True, 3)]
    assert pair.latest(tmp_path)[1]["cursor"] == 16
    restored, _ = new(pair)
    with pytest.raises(ValueError, match="identity"):
        session(tmp_path, restored, plans, assess, panel="changed", resume_run=True)
    later = session(tmp_path, restored, plans, assess, panel="cpu-panel-v1", resume_run=True)
    assert later.cursor == 16
    assert calls[-1] == (True, 3)
    assert restored[False].trainer.reference == {"frozen": 0.6}
    train_pair(later, 2)
    train_pair(later, 3)
    assert calls[3:] == [(True, 6), (False, 3), (True, 8), (False, 4)]
    assert pair.latest(tmp_path)[1]["cursor"] == 32
    with pytest.raises(pair.stability.Stop, match="complete"):
        later.add(import_module("graph_supply_audit.recovery").episode(5)[0], last=True)


@pytest.mark.parametrize("reason", ["regression", "nonfinite", "changed", "operator"])
def test_failed_paired_validation_never_publishes_the_bad_segment(
    pair: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    session = import_module("graph_supply.paired_session").Session
    monkeypatch.setattr(pair.stability, "VALIDATE_STEPS", 1)

    def assess(engine: Any, step: int) -> dict[str, float]:
        if not engine.classification and step:
            if reason == "nonfinite":
                return {"a": float("inf")}
            if reason == "changed":
                return {"b": 0.8}
            return {"a": 0.779}
        return {"a": 0.8}

    w, plans = new(pair)
    run = session(tmp_path, w, plans, assess, panel="p")
    if reason == "operator":
        (tmp_path / "STOP").touch()
    with pytest.raises(pair.stability.Stop):
        train_pair(run, 0)
    assert pair.latest(tmp_path)[1]["cursor"] == 0
    assert run.stopped
    assert all(t.trainer.net.training for t in w.values())
    if reason == "operator":
        assert not any(t.step or t.pending for t in w.values())
    with pytest.raises(pair.stability.Stop, match="halted"):
        train_pair(run, 1)
    log = (tmp_path / "events.jsonl").read_text()
    assert '"section": "halt"' in log


def test_paired_periodic_save_requires_a_fully_flushed_verified_boundary(
    pair: Any, tmp_path: Path
) -> None:
    session = import_module("graph_supply.paired_session").Session

    def assess(engine: Any, step: int) -> dict[str, float]:
        return {"score": 0.2}

    now = 0.0

    def clock() -> float:
        return now

    w, plans = new(pair)
    run = session(tmp_path, w, plans, assess, panel="p", clock=clock)
    now = pair.stability.CHECKPOINT_S
    train_pair(run, 0)
    assert pair.latest(tmp_path)[1]["cursor"] == 8
    with pytest.raises(ValueError, match="cursor"):
        run.boundary(9)
    assert run.stopped


def test_guarded_variable_learner_publishes_only_after_both_heads(
    tmp_path: Path, pair: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    gpu = import_module("graph_supply.variable_gpu")
    pin = import_module("graph_supply.pinned")
    plan = import_module("graph_supply.step_schedule").Plan(20, 7, 2, 7, 40, False)
    # Keep the real accumulation and handoff, with the CPU model's FP32 grid.
    cpu = replace(plan.options()["schedule"], bf16_grid=False)
    monkeypatch.setattr(
        "graph_supply.step_schedule.Plan.options", Mock(return_value={"schedule": cpu})
    )
    episode = import_module("graph_supply_audit.recovery").episode
    session = import_module("graph_supply.paired_session").Session
    w, plans = new(pair)
    run = session(tmp_path, w, plans, Mock(return_value={"score": 0.8}), panel="frozen")
    case = SimpleNamespace(
        count=4,
        offset=0,
        calibrated=True,
        stage="A",
        role=Mock(side_effect=[("graph", 2), ("graph", 0)] * 2),
        schedule=Mock(return_value=plan),
    )
    series = SimpleNamespace(
        cases=(case,),
        groups=[SimpleNamespace(slots=(0, 1)), SimpleNamespace(slots=(2, 3))],
        ends=[2],
        index=Mock(return_value=0),
    )

    def deliver(count: int, pipe: Any, pages: Any, device: Any, update: Any, **kw: Any) -> None:
        assert count == 2
        batch = episode(0)[0]
        update(batch, 1)
        assert pair.latest(tmp_path)[1]["cursor"] == 0
        y = batch.values[..., 0] + batch.values[..., 1]
        update(type(batch)(batch.values, y[:, :14], y[:, 14:]), 2)

    monkeypatch.setattr(pin, "consume", deliver)
    gpu.consume(case, None, None, torch.device("cpu"), w, series=series, session=run)
    assert pair.latest(tmp_path)[1]["cursor"] == 4
    with pytest.raises(ValueError, match="incompatible"):
        gpu.consume(case, None, None, torch.device("cpu"), new(pair)[0], series=series, session=run)


def test_lost_last_acknowledgement_keeps_replay_evidence_before_a_checkpoint(
    tmp_path: Path, pair: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    gpu = import_module("graph_supply.variable_gpu")
    pool = import_module("graph_supply.variable_pool")
    replay = import_module("graph_supply.input_replay")
    plan = import_module("graph_supply.step_schedule").Plan(20, 7, 2, 7, 40, False)
    cpu = replace(plan.options()["schedule"], bf16_grid=False)
    monkeypatch.setattr(
        "graph_supply.step_schedule.Plan.options", Mock(return_value={"schedule": cpu})
    )
    session = import_module("graph_supply.paired_session").Session
    w, plans = new(pair)
    run = session(tmp_path, w, plans, Mock(return_value={"score": 0.8}), panel="frozen")
    case = SimpleNamespace(
        count=4,
        offset=0,
        seed=912,
        calibrated=True,
        stage="A",
        role=Mock(side_effect=[("graph", 2), ("graph", 0)] * 2),
        schedule=Mock(return_value=plan),
    )
    groups = [SimpleNamespace(slots=(i, i + 1), rows=20, width=7) for i in (0, 2)]
    series = SimpleNamespace(cases=(case,), groups=groups, ends=[2], index=Mock(return_value=0))
    batches: list[Any] = []
    for i, group in enumerate(groups):
        x = np.random.default_rng(i).standard_normal((2, 20, 7), dtype=np.float32)
        y = x[..., 0] + x[..., 1]
        if i == 0:
            y = (y > 0).astype(np.int64)
        records = tuple(
            dict(slot=s, address=s + 100, classes=2 if i == 0 else 0, location=0.0, scale=1.0)
            for s in group.slots
        )
        batches.append(pool.Batch(x, y[:, :15].copy(), y[:, 15:].copy(), records))
    pages = SimpleNamespace(read=Mock(side_effect=batches))
    grants = [dict(section="grant", slot=3, page=1, first=103)]

    def send(item: Any) -> None:
        if item[0] == "step" and item[1]["gid"] == 1:
            raise ConnectionError("lost last response")

    pipe = SimpleNamespace(
        recv=Mock(side_effect=[0.0, dict(gid=0), dict(gid=1, grants=grants)]),
        poll=Mock(return_value=True),
        send=send,
    )
    with pytest.raises(ConnectionError, match="last response"):
        gpu.consume(case, pages, pipe, torch.device("cpu"), w, series=series, session=run)
    assert pair.latest(tmp_path)[1]["cursor"] == 4
    path = tmp_path / "events.jsonl"
    log = list(map(json.loads, path.read_text().splitlines()))
    proof = [r for r in log if r["section"] == "update"]
    assert [r["input_sha256"] for r in proof] == [replay.digest(b) for b in batches]
    assert [r["addresses"] for r in proof] == [[100, 101], [102, 103]]
    assert proof[-1]["grants"] == grants
    assert proof[-1]["gid"] == 1
    assert log.index(proof[-1]) < max(i for i, r in enumerate(log) if r["section"] == "saved")
    restored = session(tmp_path, new(pair)[0], plans, Mock(), panel="frozen", resume_run=True)
    assert restored.cursor == 4
    path.write_text(path.read_text().replace(proof[-1]["input_sha256"], "b" * 64))
    with pytest.raises(ValueError, match="journal"):
        session(tmp_path, new(pair)[0], plans, Mock(), panel="frozen", resume_run=True)


@pytest.mark.parametrize("damage", [False, True])
def test_recovery_selects_the_exact_committed_parent(
    pair: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: bool
) -> None:
    session = import_module("graph_supply.paired_session").Session
    monkeypatch.setattr(pair.stability, "VALIDATE_STEPS", 1)

    def create(**options: bool) -> Any:
        w, plans = new(pair)

        def verify(trainer: Any, step: int) -> dict[str, float]:
            return {"holdout": 0.74}

        return session(tmp_path, w, plans, verify, panel="v1", **options)

    run = create()
    train_pair(run, 0)
    train_pair(run, 1)
    path = tmp_path / "events.jsonl"
    original = path.read_bytes()
    if damage:
        # Corrupt only the head's journal. Both parameter files are still intact.
        at = original.rindex(b'{"section": "update"')
        path.write_bytes(original[:at] + b"!" + original[at + 1 :])
        with pytest.raises(ValueError, match="journal"):
            create(resume_run=True)
    older = create(resume_run=True, previous=True)
    assert older.cursor == 8
    if damage:
        train_pair(older, 1)
        assert pair.latest(tmp_path, previous=True)[1]["cursor"] == 8
    else:
        # An abandoned recovery appended a divergent update, with no checkpoint.
        episode = import_module("graph_supply_audit.recovery").episode
        older.add(episode(33)[0], last=False, source={"abandoned": True})
    latest = create(resume_run=True)
    assert latest.cursor == 16
    train_pair(latest, 2)
    restored = create(resume_run=True)
    assert restored.cursor == 24
    state = torch.load(pair.latest(tmp_path)[0], map_location="cpu", weights_only=True)
    rows = pair.event_journal._selected(path, state["journal"]["bytes"], 0, 24)
    assert [r["cursor"] for r in rows] == list(range(2, 25, 2))
    assert not any("abandoned" in r for r in rows)
