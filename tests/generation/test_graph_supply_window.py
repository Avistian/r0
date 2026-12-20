"""A larger microbatch contributes proportionally more tables to its gradient."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def learner(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys, "path", ["scripts", "scripts/mixture367", "scripts/mixture366", *sys.path]
    )
    return import_module("graph_supply.learner")


def _batch(learner: Any, classification: bool, rows: int = 12, columns: int = 6, b: int = 3) -> Any:
    g = torch.Generator().manual_seed(7)
    values = torch.randn(b, rows, columns, generator=g)
    labels = (
        torch.randint(0, 2, (b, rows), generator=g)
        if classification
        else torch.randn(b, rows, generator=g)
    )
    return learner.Tensors(values, labels[:, :8], labels[:, 8:])


@pytest.mark.parametrize("classification", [True, False])
def test_gradient_matches_one_per_table_with_unequal_microbatches(
    learner: Any, classification: bool
) -> None:
    device = torch.device("cpu")
    batch = _batch(learner, classification)
    full = learner.Training(classification, device=device, profile="cpu")
    split = learner.Training(classification, device=device, profile="cpu")
    window = learner.Window(split, initial=0)
    full.update(batch, step=1)
    for i, cut in enumerate((slice(None, 1), slice(1, None))):
        chunk = learner.Tensors(batch.values[cut], batch.support[cut], batch.labels[cut])
        result = window.add(chunk, last=i == 1)
        if i == 0:
            assert result["grad_norm"] is None
            assert not result["stepped"]
        else:
            assert result["stepped"]
            assert result["grad_norm"] > 0
            assert result["window"] == 3
    assert window.pending == 0
    for p, q in zip(full.net.parameters(), split.net.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=0.0005, atol=2e-6)


def test_single_trunk_updates_both_heads_and_excludes_the_inactive_decoder(learner: Any) -> None:
    model = learner.Training(None, device=torch.device("cpu"), profile="cpu")
    trunk = next(model.net.icl[0].parameters())
    window = learner.Window(model, initial=0)
    for i, head in enumerate((True, False), 1):
        active = model.net.classification if head else model.net.regression
        inactive = model.net.regression if head else model.net.classification
        frozen = [p.detach().clone() for p in inactive.parameters()]
        copy = trunk.detach().clone()
        info = window.add(_batch(learner, head), last=True)
        assert info["optimizer_step"] == i
        assert any(p.grad is not None for p in active.parameters())
        assert all(p.grad is None for p in inactive.parameters())
        assert not torch.equal(trunk, copy)
        assert all(torch.equal(p, x) for p, x in zip(inactive.parameters(), frozen, strict=True))
