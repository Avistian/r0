"""Audit opt-in mixed precision only on the metered regression specialist."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


@pytest.fixture
def guard() -> Any:
    return import_module("pretrain.score_guard")


def packet(first: int) -> Any:
    plan = import_module("pretrain.plan")
    return dict(
        arm="pretrain",
        stage="A",
        first=first,
        cores=64,
        policy=plan.METERED,
        campaign=dict(total=45_000_000, version=plan.VERSION),
    )


def specialist(is_class: bool) -> Any:
    model = import_module("r0.modules.model")
    block = import_module("r0.modules.model.lib.tabicl_attention")
    rng = torch.Generator().manual_seed(41624)
    net = SimpleNamespace(
        column=[block.InducedColumn(32, 8, 8, True, rng) for _ in range(3)],
        icl=[block.Block(32, 8, True, rng, scalable=True) for _ in range(12)],
        context_memory=None,
        config=SimpleNamespace(task="classification" if is_class else "regression"),
    )
    for layer in net.icl:
        layer.scale.fp32 = layer.scale.recompute = True
    net.use_centered_support = lambda: model.TabICLv2.use_centered_support(net)
    return SimpleNamespace(trainer=SimpleNamespace(classification=is_class, net=net))


def test_scope_and_historical_packets(guard: Any) -> None:
    assert not guard.center_required({})
    assert not guard.center_required(packet(11_210_000))
    assert not guard.center_required(packet(12_290_000))
    retry = dict(
        packet(12_290_000),
        attempt=2,
        job="pretrain-45-0014-a2",
        retry_of="pretrain-45-0014",
    )
    assert guard.center_required(retry)
    for key, wrong in (
        ("attempt", 1),
        ("job", "pretrain-45-0014"),
        ("retry_of", None),
        ("stage", "B"),
        ("first", 12_250_000),
    ):
        assert not guard.center_required({**retry, key: wrong})
    with pytest.raises(ValueError, match="metered"):
        guard.center_required(dict(packet(13_370_000), cores=4))
    for stage, cursor in [("A", 12_330_000), ("B", 40_950_000), ("C", 44_100_000)]:
        assert guard.center_required(dict(packet(cursor), stage=stage))
    windows = {key: specialist(key) for key in (False, True)}
    guard.install(packet(12_290_000), windows)
    assert all(not b.center_support for w in windows.values() for b in w.trainer.net.icl)


def run_blocks(blocks: Any, *, compact: bool) -> None:
    x = torch.randn(2, 15, 32, generator=torch.Generator().manual_seed(632))
    for i, block in enumerate(blocks):
        if i == 11 and compact:
            x = block(x[:, 10:], x[:, :10], packed=True)
        else:
            x = block(x, context=10, packed=compact)
    parameters = tuple(p for b in blocks for p in b.parameters())
    gradients = torch.autograd.grad(x.float().square().mean(), parameters)
    assert all(torch.isfinite(g).all() for g in gradients)


def test_accumulation_and_two_consecutive_updates(guard: Any, capsys: Any) -> None:
    module = import_module("r0.modules.model.lib.tabicl_attention")
    windows = {key: specialist(key) for key in (False, True)}
    guard.install(packet(13_370_000), windows)
    assert "stage=precision head=reg" in capsys.readouterr().out
    assert isinstance(windows[True].score_guard, guard.ClassifierGuard)
    assert all(not b.center_support for b in windows[True].trainer.net.icl)
    net = windows[False].trainer.net
    assert all(b.center_support for b in net.icl)
    with patch.object(module, "centered_attention", wraps=module.centered_attention) as call:
        for count in (2, 1):
            for i in range(count):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    run_blocks(net.icl, compact=bool(i))
            data = windows[False].score_guard.apply()
            assert data["precision"] == "support-derivative-bf16-v1"
            assert data["batches"] == count
            assert len(data["maximum"]) == 32
        assert call.call_count == 36


@pytest.mark.parametrize("failure", ["disabled", "dtype"])
def test_missing_bf16_call_rejected(guard: Any, failure: str) -> None:
    windows = {key: specialist(key) for key in (False, True)}
    guard.install(packet(13_370_000), windows)
    blocks = windows[False].trainer.net.icl
    if failure == "disabled":
        blocks[7].center_support = False
    with (
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=failure != "dtype"),
        pytest.raises(ValueError, match="precision"),
    ):
        run_blocks(blocks, compact=True)


def test_missing_layer_rejected_even_when_all_qk_meters_ran(guard: Any) -> None:
    windows = {key: specialist(key) for key in (False, True)}
    guard.install(packet(13_370_000), windows)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        run_blocks(windows[False].trainer.net.icl[:11], compact=False)
    with pytest.raises(ValueError, match="incomplete regression attention precision"):
        windows[False].score_guard.apply()


def test_receipt_must_match_packet_and_head(guard: Any) -> None:
    ordinary = dict(version=guard.VERSION, batches=1, maximum=[0.1] * 32, clipped=0)
    centered = dict(ordinary, precision="support-derivative-bf16-v1")
    row = dict(gid=7, classification=False, stepped=True, qk_guard=centered)
    proof = guard.audit([row], {7: centered}, columns=True, centered=True)
    assert proof["precision"] == dict(version="support-derivative-bf16-v1", regression=1)
    guard.verify(row, centered, 1)
    for data, active in (
        (ordinary, True),
        (centered, False),
        (dict(centered, precision="other"), True),
        (dict(centered, precision="support-center-bf16-v1"), True),
    ):
        with pytest.raises(ValueError, match="attention"):
            guard.audit([dict(row, qk_guard=data)], {7: data}, centered=active)
    classifier = dict(centered, maximum=[0.1] * 8)
    with pytest.raises(ValueError, match="attention"):
        guard.verify(
            dict(row, classification=True, qk_guard=classifier), classifier, 1, centered=True
        )
