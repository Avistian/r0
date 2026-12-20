"""Accelerator rates require a full forward, loss, backward and optimizer step."""

import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch


@pytest.fixture
def learner(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.learner")


@pytest.mark.parametrize("classes", [0, 2, 6])
def test_query_loss_matches_each_reference_specialist(learner: Any, classes: int) -> None:
    transport = import_module("graph_supply.transport")
    reference = import_module("mixture367.tabicl_specialists")
    dtype = np.int64 if classes else np.float32
    batch = transport.Batch(
        np.ones((2, 12, 8), np.float32),
        np.zeros((2, 9), dtype=dtype),
        np.array([[0, 1, 1], [1, 1, 0]], dtype=dtype),
        tuple(dict(classes=classes, location=17.7 + j, scale=3.12 + j) for j in range(2)),
    )
    inputs = learner.tensors(batch, device=torch.device("cpu"))
    torch.testing.assert_close(inputs.support, torch.tensor(batch.support))
    raw = torch.randn((2, 3, 10 if classes else 999), generator=torch.Generator().manual_seed(415))
    raw.requires_grad_()
    predictions = [
        SimpleNamespace(
            raw=raw[i],
            query_ids=("r0", "r1", "r2"),
            classes=tuple(map(str, range(classes))),
            target_location=r["location"],
            target_scale=r["scale"],
        )
        for i, r in enumerate(batch.records)
    ]
    expected = torch.stack(
        [reference.v2_loss(predictions[i], batch.labels[i].tolist()) for i in range(2)]
    ).mean()
    actual = learner.loss(raw, inputs.labels)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, raw)[0], torch.autograd.grad(expected, raw)[0]
    )


def test_rate_counts_only_measured_work_and_all_wait(learner: Any) -> None:
    demand = import_module("graph_supply.demand")
    n = 4096
    elapsed = 5.0
    updates = [dict(classification=True, count=3), dict(classification=False, count=2)]
    report = learner.rates(updates, rows=n, features=512, elapsed=elapsed, wait=0.25)
    expected = 3 * (
        3 * demand.forward_flops(n, 512, 3072, True) + 2 * demand.forward_flops(n, 512, 3072, False)
    )
    assert report["tables"] == 5
    assert report["tables_per_second"] == 1.0
    assert report["mfu"] == pytest.approx(expected / (312e12 * elapsed))
    assert report["wait_fraction"] == pytest.approx(0.05)
    assert not report["wait_passed"]
    for bad in [-1, 6.0, float("nan")]:
        with pytest.raises(ValueError, match="learner interval"):
            learner.rates(updates, rows=n, features=512, elapsed=elapsed, wait=bad)
    with pytest.raises(ValueError, match="learner interval"):
        learner.rates([], rows=n, features=512, elapsed=elapsed, wait=0.0)


@pytest.mark.parametrize("classification", [False, True])
def test_probe_executes_full_real_update_on_the_selected_head(
    learner: Any, classification: bool
) -> None:
    rng = torch.Generator().manual_seed(416)
    x = torch.randn((1, 16, 5), generator=rng)
    y = (
        torch.randint(0, 2, (1, 16), generator=rng)
        if classification
        else torch.randn((1, 16), generator=rng)
    )
    batch = learner.Tensors(x, y[:, :12], y[:, 12:])
    trainer = learner.Training(classification, device=torch.device("cpu"), profile="cpu")
    old = trainer.net.group.weight.detach().clone()
    row = trainer.update(batch, step=1)
    assert row["count"] == 1
    assert row["classification"] == classification
    assert row["loss"] > 0
    assert row["grad_norm"] > 0
    assert not torch.equal(old, trainer.net.group.weight)
    with pytest.raises(ValueError, match="incorrect specialist"):
        trainer.update(
            learner.Tensors(
                x, 1.0 - y[:, :12].float() if classification else y[:, :12].long(), y[:, 12:]
            ),
            step=2,
        )


@pytest.mark.parametrize("classification", [False, True])
def test_larger_tiles_match_all_logits_and_gradients(learner: Any, classification: bool) -> None:
    from r0.modules.model import TabICLv2, TabICLv2Config

    remat = import_module("mixture367.tabicl_recompute")
    rng = torch.Generator().manual_seed(416)
    x = torch.randn((2, 37, 35), generator=rng)
    y = (
        torch.randint(0, 2, (2, 27), generator=rng)
        if classification
        else torch.randn((2, 27), generator=rng)
    )
    config = TabICLv2Config(
        profile="cpu", task="classification" if classification else "regression", v2_layout=True
    )
    net = TabICLv2(config, rng=rng)
    params = list(net.parameters())

    def gradients(scores: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(scores.square().mean(), params)

    baseline = net.forward_prepared_tables(x, y)
    original = gradients(baseline)
    with remat.recompute(net, columns_per_chunk=13):
        test = net.forward_prepared_tables(x, y, row_tokens=312)
        observed = gradients(test)
    torch.testing.assert_close(test, baseline, atol=2e-6, rtol=2e-5)
    assert len(observed) == len(original) > 1
    for value, expected in zip(observed, original, strict=True):
        torch.testing.assert_close(value, expected, atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="invalid prepared"):
        net.forward_prepared_tables(x, y, row_tokens=0)
    with (
        pytest.raises(ValueError, match="positive column tile"),
        remat.recompute(net, columns_per_chunk=-1),
    ):
        net.forward_prepared_tables(x, y)


@pytest.mark.parametrize("classes", [0, 2])
def test_acknowledgement_releases_all_cpu_storage(learner: Any, classes: int) -> None:
    transport = import_module("graph_supply.transport")
    pinned = import_module("graph_supply.pinned")
    dtype = np.int64 if classes else np.float32
    batch = transport.Batch(
        np.ones((2, 12, 8), np.float32),
        np.zeros((2, 9), dtype=dtype),
        np.ones((2, 3), dtype=dtype),
        tuple(dict(classes=classes, location=0.0, scale=1.0) for _ in range(2)),
    )
    device = torch.device("cpu")
    direct = learner.tensors(batch, device=device)
    staged = pinned.Copy(device).transfer(batch)
    # Simulate the worker refilling the same page as soon as the copy is acknowledged.
    for source in (batch.values, batch.support, batch.labels):
        source.fill(3)
    for received in (direct, staged):
        assert torch.all(received.values == 1)
        assert torch.all(received.support == 0)
        assert torch.all(received.labels == 1)
