"""Use row replication as an oracle for changing the length feature in attention."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
import torch

from r0.modules import model


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("context_scale")


@torch.inference_mode()
@pytest.mark.parametrize("task", ["multiclass", "regression"])
def test_fixed_length_predicts_as_if_each_key_appeared_four_times(
    audit: ModuleType, task: str
) -> None:
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", v2_layout=True),
        rng=torch.Generator().manual_seed(367),
    ).eval()
    short, long, _ = audit.stress.example(task, "dense", 0)
    repeat = replace(
        short,
        context=tuple(
            replace(row, id=f"rep{j}-{row.id}") for j in range(4) for row in short.context
        ),
        context_targets=short.context_targets * 4,
    )
    before = net(short)
    changed = audit.fixed_length(net, short)
    assert changed.query_ids == before.query_ids
    assert (changed.raw - before.raw).abs().max() > 1e-5
    torch.testing.assert_close(changed.raw, net(repeat).raw, rtol=2e-5, atol=2e-5)
    assert torch.equal(net(short).raw, before.raw)
    assert torch.equal(audit.fixed_length(net, long).raw, net(long).raw)


def test_length_override_releases_hooks_on_invalid_calls(audit: ModuleType) -> None:
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", v2_layout=True),
        rng=torch.Generator().manual_seed(19),
    )
    short, _, _ = audit.stress.example("binary", "dense", 0)
    with pytest.raises(ValueError, match="evaluation"):
        audit.fixed_length(net, short)
    net.eval()
    before = net(short).raw
    with (
        pytest.raises(ValueError, match="context length"),
        audit.fixed_scales(net, short.context_count + 1),
    ):
        net(short)
    assert torch.equal(net(short).raw, before)
