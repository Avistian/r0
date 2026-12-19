"""Check the per-matrix polynomial, momentum and missing-task behavior of v2 Muon."""

import math
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
opt = import_module("mixture367.tabicl_optimization")


def direction(g: torch.Tensor) -> torch.Tensor:
    """Independent quintic on singular values, including near-zero gradients."""
    matrix = g.detach().cpu().double().numpy()
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    s = s / (np.linalg.norm(matrix) + 1e-7)
    for _ in range(5):
        s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
    return torch.tensor((u * s) @ vh, dtype=torch.float32)


def test_batched_muon_tracks_the_quintic_on_every_matrix_and_skips_missing_tasks() -> None:
    rng = torch.Generator().manual_seed(7)
    shapes = [(7, 3), (3, 7), (7, 1), (7, 3), (3, 7), (7, 1), (3, 7)]
    weights = [torch.nn.Parameter(torch.randn(s, generator=rng)) for s in shapes]
    initial = [p.detach().clone() for p in weights]
    moments = [torch.zeros_like(p) for p in weights]
    expected = [w.clone() for w in initial]
    lr = 0.0008
    optimizer = opt.FP32Muon(weights, lr=lr)
    for step in (1, 2, 3):
        optimizer.zero_grad(set_to_none=True)
        for i, p in enumerate(weights):
            if (i, step) in {(2, 1), (0, 2), (4, 3)}:
                continue
            g = torch.randn(p.shape, generator=rng)
            if i == 3:
                g.zero_()
            if i in (4, 5):
                g *= 1e-10
            if i == 6:
                g[1] = g[0]
            p.grad = g
            moments[i] = 0.9 * moments[i] + g
            d = direction(g + 0.9 * moments[i])
            expected[i] = (1 - 0.01 * lr) * expected[i] - 0.2 * lr * math.sqrt(max(p.shape)) * d
        optimizer.step()
        for i, p in enumerate(weights):
            torch.testing.assert_close(p.detach(), expected[i], rtol=0, atol=6e-7)
            if i == 2 and step == 1:
                assert p not in optimizer.state
                assert torch.equal(p, initial[i])
            else:
                torch.testing.assert_close(optimizer.state[p]["momentum_buffer"], moments[i])
        if step == 2:
            restored = opt.FP32Muon(weights, lr=lr)
            restored.load_state_dict(optimizer.state_dict())
            optimizer = restored


def test_reject_silent_precision_and_shape_changes() -> None:
    for p in (torch.ones(2, 5, dtype=torch.bfloat16), torch.ones(3)):
        with pytest.raises(ValueError, match="FP32 matrices"):
            opt.FP32Muon([torch.nn.Parameter(p)], lr=0.0008)


def test_full_reference_optimizer_uses_packed_qkv_and_independent_momentum() -> None:
    probe = import_module("mixture367.modal_reference")
    training = import_module("mixture367.tabicl_train")
    settings = dict(probe.spec("v2-896-a"), profile="cpu", optimizer="muon-v2-fp32")
    net = training.build(settings, "cpu")
    optimizer = opt.build(net, settings)
    assert isinstance(optimizer.groups["muon"], opt.FP32Muon)
    layer = net.classification.row[0]
    before = torch.cat([x.weight.detach() for x in (layer.q, layer.k, layer.v)])
    fixed = net.regression.cls.detach().clone()
    rng = torch.Generator().manual_seed(7)
    optimizer.prepare(1)
    optimizer.zero_grad(set_to_none=True)
    g = torch.randn(before.shape, generator=rng)
    for sub, grad in zip((layer.q, layer.k, layer.v), g.chunk(3), strict=True):
        sub.weight.grad = grad
    optimizer.step()
    actual = torch.cat([x.weight.detach() for x in (layer.q, layer.k, layer.v)])
    lr = optimizer.rates(1)["muon"]
    expected = before * (1 - 0.01 * lr) - 0.2 * lr * math.sqrt(len(g)) * direction(1.9 * g)
    torch.testing.assert_close(actual, expected, rtol=0, atol=6e-7)
    assert len(optimizer.state_dict()["muon"]["state"]) == 1
    assert torch.equal(net.regression.cls, fixed)
    with pytest.raises(ValueError, match="v2 layout"):
        opt.build(net, dict(settings, v2_layout=False))
