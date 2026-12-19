"""Preserve training gradients while skipping duplicate and discarded receivers."""

import sys
from importlib import import_module

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from r0.modules import model


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize(("recompute", "first"), [(False, False), (False, True), (True, False)])
def test_query_reuse_keeps_outputs_and_every_gradient(
    classification: bool, recompute: bool, first: bool
) -> None:
    rng = torch.Generator().manual_seed(26955)
    task = "classification" if classification else "regression"
    net = model.TabICLv2(model.TabICLv2Config(profile="small", task=task, v2_layout=True), rng=rng)
    # Exercise nonzero query scaling gradients at the comparison point.
    with torch.no_grad():
        for name, value in net.named_parameters():
            if ".scale.gate.2.weight" in name:
                value.normal_(0, 0.02, generator=rng)
    x = torch.randn((3, 29, 13), generator=rng).requires_grad_()
    y = (
        torch.randint(0, 7, (3, 21), generator=rng)
        if classification
        else torch.randn((3, 21), generator=rng)
    )
    params = [x, *net.parameters()]
    expected = net.forward_prepared_tables(x, y)
    signal = torch.randn(expected.shape, generator=rng)
    reference = torch.autograd.grad((expected * signal).sum(), params)
    schedule = model.TableSchedule(
        columns=6,
        rows=13,
        recompute=recompute,
        checkpoint_first=first,
        packed=True,
        pooled=True,
        compact_queries=True,
    )
    actual = net.forward_prepared_tables(x, y, schedule=schedule)
    received = torch.autograd.grad((actual * signal).sum(), params)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=4e-5)
    assert torch.count_nonzero(received[0][:, :21]) > 0
    assert torch.count_nonzero(received[0][:, 21:]) > 0
    for new, old in zip(received, reference, strict=True):
        torch.testing.assert_close(new, old, atol=4e-4, rtol=4e-4)


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize(("batch", "columns"), [(1, 1), (3, 5), (2, 19)])
def test_compact_query_accounting_counts_real_matrix_multiplies(
    monkeypatch: pytest.MonkeyPatch, classification: bool, batch: int, columns: int
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    demand = import_module("graph_supply.demand")
    rng = torch.Generator().manual_seed(331)
    task = "classification" if classification else "regression"
    net = model.TabICLv2(model.TabICLv2Config(profile="small", task=task, v2_layout=True), rng=rng)
    x = torch.randn((batch, 32, 19), generator=rng)
    y = (
        torch.randint(0, 5, (batch, 24), generator=rng)
        if classification
        else torch.randn((batch, 24), generator=rng)
    )
    net.requires_grad_(False)
    work: list[int] = []
    for compact in (False, True):
        s = model.TableSchedule(
            columns=columns,
            rows=17,
            recompute=False,
            packed=True,
            pooled=True,
            compact_queries=compact,
        )
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
            net.forward_prepared_tables(x, y, schedule=s)
        expected = demand.batch_forward_flops(32, 19, 24, classification, batch, s, profile="small")
        assert counter.get_total_flops() == expected
        work.append(expected)
    assert work[1] < work[0]
