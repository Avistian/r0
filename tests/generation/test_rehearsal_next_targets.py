"""Rare support-scaled query values must not destroy the regression monitor."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch


@pytest.fixture
def targets(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.targets")


def batch(labels: list[float], *, scale: float = 1.0, classes: int = 0) -> Any:
    transport = import_module("graph_supply.transport")
    c = transport.context_size(128)
    query = np.zeros((1, 128 - c), dtype=np.int64 if classes else np.float32)
    query[0, : len(labels)] = labels
    return transport.Batch(
        np.zeros((1, 128, 5), np.float32),
        np.zeros((1, c), query.dtype),
        query,
        (dict(slot=1, address=2, classes=classes, location=0.0, scale=scale),),
    )


def test_rehearsal_tail_stays_observable_and_loss_gradients_are_preserved(targets: Any) -> None:
    learner = import_module("graph_supply.learner")
    value = batch([1.7049136672361496e22, -1.975906e15, 0.125])
    inputs = learner.borrowed(value)
    prepared, diag = targets.prepare(value)
    assert diag["max_abs_z"] == pytest.approx(1.7049136672361496e22)
    assert diag["bounded_queries"] == 2
    assert diag["bounded_tables"] == 1
    assert torch.equal(inputs.values, prepared.values)
    assert torch.equal(inputs.support, prepared.support)
    assert torch.equal(inputs.labels[:, 2:], prepared.labels[:, 2:])
    assert prepared.labels[0, :2].tolist() == [32.0, -32.0]
    assert value.labels[0, 0] > 1e22
    p = torch.linspace(-8, 8, 999).repeat(1, inputs.labels.size(1), 1).requires_grad_()
    raw = learner.loss(p, inputs.labels)
    fixed = learner.loss(p, prepared.labels)
    assert raw > 1e18
    assert fixed < 32
    assert torch.equal(torch.autograd.grad(raw, p)[0], torch.autograd.grad(fixed, p)[0])


def test_guard_runs_before_the_float32_cast(targets: Any) -> None:
    prepared, diag = targets.prepare(batch([2e38], scale=1e-10))
    assert diag["max_abs_z"] == pytest.approx(2e48)
    assert prepared.labels[0, 0] == 32
    for bad in (batch([float("inf")]), batch([1.0], scale=0), batch([1.0], scale=float("nan"))):
        with pytest.raises(ValueError, match="nonfinite|scale"):
            targets.prepare(bad)


def test_no_change_to_ordinary_tasks_or_classification(targets: Any) -> None:
    learner = import_module("graph_supply.learner")
    for value in (batch([0.0, 1.0], classes=2), batch([-0.5, 0.0, 2.0], scale=0.15)):
        original = learner.borrowed(value)
        after, diag = targets.prepare(value)
        assert torch.equal(after.labels, original.labels)
        assert torch.equal(after.values, original.values)
        assert torch.equal(after.support, original.support)
        assert not diag.get("bounded_queries")


def test_store_the_worst_synthetic_table_before_reusing_a_page(
    targets: Any, tmp_path: Path
) -> None:
    replay = import_module("graph_supply.input_replay")
    retain = import_module("rehearsal.next_run.retain")
    keep = retain.Worst()
    assert keep.save(tmp_path) is None
    ordinary = batch([0.3])
    keep.observe(ordinary, targets.prepare(ordinary)[1])
    assert keep.save(tmp_path) is None
    desired = ordinary.copy()
    for value in (45.0, 1.70491e22, 111.0):
        raw = batch([value], scale=0.25)
        raw.values[0, 5, 1] = -321.0
        if value > 1e15:
            desired = raw.copy()
        keep.observe(raw, targets.prepare(raw)[1])
        raw.values[:] = 0.0
        raw.labels[:] = 0.0
        raw.records[0]["scale"] = 2.0
    evidence = keep.save(tmp_path)
    assert evidence["count"] == 1
    assert evidence["max_abs_z"] == pytest.approx(1.70491e22 / 0.25)
    restored = retain.restore(tmp_path, evidence)
    assert replay.digest(restored) == evidence["sha256"]
    assert restored.values[0, 5, 1] == -321.0
    assert restored.labels[0, 0] == pytest.approx(1.70491e22)
    assert np.array_equal(restored.labels, desired.labels)
    assert restored.records[0]["scale"] == 0.25
    with pytest.raises(ValueError, match="different|differs"):
        retain.restore(tmp_path, dict(evidence, sha256="0" * 64))
    with pytest.raises(ValueError, match="maximum"):
        retain.restore(tmp_path, dict(evidence, max_abs_z=7))


def test_target_overflow_is_recorded_before_casting(targets: Any) -> None:
    value = batch([1.0e32], scale=1e-10)
    result, report = targets.prepare(value)
    assert report["max_abs_z"] > np.finfo(np.float32).max.item()
    assert report["above_fp32"] == 1
    assert result.labels[0, 0] == 32
    with pytest.raises(ValueError, match="scale"):
        targets.prepare(batch([0.0], scale=0))
