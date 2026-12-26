"""Precision of the support reduction during mixed precision training."""

from copy import deepcopy
from importlib import import_module
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from r0.modules import model


def _net() -> model.TabICLv2:
    network = model.TabICLv2(
        model.TabICLv2Config("regression", "cpu", v2_layout=True),
        rng=torch.Generator().manual_seed(7),
    )
    network.use_fp32_query_scaling(recompute=True)
    return network


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(14122)

    def tensor(size: int, offset: float) -> torch.Tensor:
        x = torch.randn(2, 8, size, 16, generator=rng) + offset
        return x.bfloat16().requires_grad_()

    return tensor(17, 0), tensor(13, 30), tensor(13, -19)


def test_native_output_and_centered_gradient_share_operands() -> None:
    attention = import_module("r0.modules.model.lib.tabicl_attention")
    q, k, v = _inputs()
    got = attention.centered_attention(q, k, v)
    key, value = k.float(), v.float()
    offset = value.mean(2, keepdim=True)
    ref = F.scaled_dot_product_attention(
        q, (key - key.mean(2, keepdim=True)).bfloat16(), (value - offset).bfloat16()
    )
    expected = (ref.float() + offset).bfloat16()
    assert got.dtype == torch.bfloat16
    original = F.scaled_dot_product_attention(q, k, v)
    assert not torch.equal(original, expected)
    assert torch.equal(got, original)
    chain = torch.randn(got.shape, generator=torch.Generator().manual_seed(589)).bfloat16()
    observed = torch.autograd.grad(got, (q, k, v), chain)
    reference = torch.autograd.grad(expected, (q, k, v), chain)
    for x, y in zip(observed, reference, strict=True):
        assert torch.equal(x, y)
    extended = attention.centered_attention(torch.cat([q, -q + 33], 2), k, v)
    torch.testing.assert_close(extended[:, :, :17], got, rtol=0.008, atol=0.001)


def test_derivatives_match_independent_softmax_without_rounding() -> None:
    attention = import_module("r0.modules.model.lib.tabicl_attention")
    q, k, v = (x.detach().float().requires_grad_() for x in _inputs())
    got = attention.centered_attention(q, k, v)
    expected = torch.softmax(q @ k.transpose(-1, -2) / 4.0, -1) @ v
    chain = torch.randn(got.shape, generator=torch.Generator().manual_seed(998))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=5e-5)
    for x, y in zip(
        torch.autograd.grad(got, (q, k, v), chain),
        torch.autograd.grad(expected, (q, k, v), chain),
        strict=True,
    ):
        torch.testing.assert_close(x, y, rtol=0.001, atol=0.0005)


def test_support_centering_is_local_to_the_regression_context() -> None:
    classifier = model.TabICLv2(
        model.TabICLv2Config("classification", "cpu", v2_layout=True),
        rng=torch.Generator().manual_seed(8),
    )
    with pytest.raises(ValueError, match="regression"):
        classifier.use_centered_support()
    net = _net()
    original = deepcopy(net.state_dict())
    net.use_centered_support()
    net.load_state_dict(original, strict=True)
    assert all(torch.equal(value, original[k]) for k, value in net.state_dict().items())
    assert all(getattr(b, "center_support", False) for b in net.icl)
    assert all(not getattr(b, "center_support", False) for b in net.row)
    assert not any(getattr(b, "center_support", False) for b in net.column.modules())
    assert not any(getattr(b, "center_support", False) for b in classifier.modules())


@pytest.mark.parametrize("compact", [False, True])
def test_unchanged_predictions_during_bf16_training(compact: bool) -> None:
    net = _net()
    rng = torch.Generator().manual_seed(627)
    x = torch.randn(2, 41, 5, generator=rng)
    y = torch.randn(2, 28, generator=rng)
    schedule = model.TableSchedule(
        32, 192, packed=True, pooled=True, recompute=False, compact_queries=compact
    )
    module = import_module("r0.modules.model.lib.tabicl_attention")
    real = module.centered_attention
    visits: list[tuple[int, int]] = []

    def spy(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Any:
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        visits.append((q.size(-2), k.size(-2)))
        return real(q, k, v)

    def forward() -> torch.Tensor:
        return net.forward_prepared_tables(x, y, schedule=schedule)

    with patch.object(module, "centered_attention", spy):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw = forward()
        net.use_centered_support()
        assert torch.isfinite(forward()).all()
        net.eval()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(raw, forward())
        net.train()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(raw, forward())
        assert not visits
        with torch.autocast("cpu", dtype=torch.bfloat16):
            centered = forward()
        assert torch.equal(raw, centered)
        assert visits == [(41, 28)] * (len(net.icl) - 1) + [(13 if compact else 41, 28)]
        gradients = torch.autograd.grad(centered.square().mean(), tuple(net.icl.parameters()))
        assert all(torch.isfinite(g).all() for g in gradients)


def test_only_the_centered_attention_graph_is_retained() -> None:
    attention = import_module("r0.modules.model.lib.tabicl_attention")
    q, k, v = _inputs()
    native = F.scaled_dot_product_attention
    visits: list[bool] = []

    def observe(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        visits.append(torch.is_grad_enabled())
        assert query is q
        if len(visits) == 1:
            assert key is k
            assert value is v
        else:
            assert key is not k
            assert value is not v
        return native(query, key, value)

    with patch.object(F, "scaled_dot_product_attention", observe):
        y = attention.centered_attention(q, k, v)
        y.float().sum().backward()
    assert visits == [False, True]
    assert all(t.grad is not None for t in (q, k, v))


def test_no_extra_fp32_grid_saved_for_backward() -> None:
    attention = import_module("r0.modules.model.lib.tabicl_attention")
    q, k, v = _inputs()
    captured: list[torch.Tensor] = []

    def save(x: torch.Tensor) -> torch.Tensor:
        captured.append(x)
        return x

    with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
        out = attention.centered_attention(q, k, v)
    out.float().sum().backward()
    assert captured
    assert all(a.grad is not None for a in (q, k, v))
    assert not any(t.dtype == torch.float32 and t.shape in (q.shape, k.shape) for t in captured)
