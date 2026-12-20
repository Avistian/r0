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
