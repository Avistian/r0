"""Count only executed matmuls when pooling and fusing transformer projections."""

import sys
from importlib import import_module

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from r0.modules import model


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize(("packed", "pooled"), [(True, False), (False, True), (True, True)])
def test_pooled_schedule_counts_only_executed_work(
    monkeypatch: pytest.MonkeyPatch, classification: bool, packed: bool, pooled: bool
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    demand = import_module("graph_supply.demand")
    rng = torch.Generator().manual_seed(683)
    task = "classification" if classification else "regression"
    net = model.TabICLv2(model.TabICLv2Config(profile="small", task=task, v2_layout=True), rng=rng)
    x = torch.randn((1, 23, 19), generator=rng)
    y = (
        torch.randint(0, 3, (1, 17), generator=rng)
        if classification
        else torch.randn((1, 17), generator=rng)
    )
    schedule = model.TableSchedule(
        columns=19, rows=23, recompute=False, packed=packed, pooled=pooled
    )
    net.requires_grad_(False)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        actual = net.forward_prepared_tables(x, y, schedule=schedule)
    original = net.forward_prepared_tables(x, y)
    torch.testing.assert_close(actual, original, atol=2e-6, rtol=3e-5)
    expected = demand.forward_flops(23, 19, 17, classification, profile="small", pooled=pooled)
    assert counter.get_total_flops() == expected
    assert (expected < demand.forward_flops(23, 19, 17, classification, profile="small")) == pooled


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_pooled_schedule_uses_all_keys_and_preserves_every_gradient(
    classification: bool, checkpoint: bool
) -> None:
    rng = torch.Generator().manual_seed(683)
    task = "classification" if classification else "regression"
    net = model.TabICLv2(model.TabICLv2Config(profile="small", task=task, v2_layout=True), rng=rng)
    x = torch.randn((2, 31, 23), generator=rng).requires_grad_()
    y = (
        torch.randint(0, 3, (2, 24), generator=rng)
        if classification
        else torch.randn((2, 24), generator=rng)
    )
    params = [x, *net.parameters()]
    original = net.forward_prepared_tables(x, y)
    probe = torch.randn(original.shape, generator=rng)
    baseline = torch.autograd.grad((original * probe).sum(), params)
    schedule = model.TableSchedule(
        columns=8, rows=13, recompute=checkpoint, packed=True, pooled=True
    )
    actual = net.forward_prepared_tables(x, y, schedule=schedule)
    candidate = torch.autograd.grad((actual * probe).sum(), params)
    torch.testing.assert_close(actual, original, atol=2e-6, rtol=3e-5)
    assert torch.count_nonzero(candidate[0][:, :, -1]) > 0
    for received, expected in zip(candidate, baseline, strict=True):
        torch.testing.assert_close(received, expected, atol=3e-4, rtol=3e-4)


def test_pooled_variants_can_never_claim_the_unpooled_mfu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    app = import_module("graph_supply.a100")
    gpu = import_module("graph_supply.gpu_budget")
    audit = import_module("graph_supply_audit.accelerator")
    assert float(gpu.maximum_usd("operators")) < 2
    cases = app.operator_cases()
    assert {c.rows for c in cases} == {4096, 25000, 60000}
    assert [c for c in cases if c.packed and not c.pooled]
    assert [c for c in cases if not c.packed and c.pooled]
    assert [c for c in cases if not c.packed and not c.pooled]
    items = [dict(step=1, classification=True, count=1, seconds=0.8, loss=1.2, grad_norm=3.0)]
    for case in cases:
        settings = app.settings(case)["schedule"]
        assert settings.packed == case.packed
        assert settings.pooled == case.pooled
        stats = app.learner.rates(
            items, rows=case.rows, features=512, elapsed=0.8, wait=0, pooled=case.pooled
        )
        audit.clock(items, stats, case.rows, first=1, pooled=case.pooled)
        with pytest.raises(ValueError, match="clock"):
            audit.clock(items, stats, case.rows, first=1, pooled=not case.pooled)
    assert all(not c.pooled and not c.packed for c in app.stage_cases())


def test_attention_diagnostics_preserve_query_key_value_shape_and_full_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    attention = import_module("graph_supply.attention")
    rng = torch.Generator().manual_seed(249)
    inputs = attention.inputs((2, 17, 7, 8), rng, device="cpu", dtype=torch.float32)
    result = attention.step(inputs)
    assert [tuple(t.shape) for t in result] == [
        (2, 8, 17, 8),
        (2, 8, 17, 8),
        (2, 8, 7, 8),
        (2, 8, 7, 8),
    ]
    assert all(torch.isfinite(t).all() for t in result)
    assert max(attention.relative(result, result)) == 0
    assert min(attention.relative(result, [v * 2 for v in result])) == pytest.approx(1.0)
