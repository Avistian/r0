"""Preserve training gradients while skipping duplicate and discarded receivers."""

import sys
from importlib import import_module

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from r0.modules import model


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
