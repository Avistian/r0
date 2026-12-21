"""The million-table rehearsal has its own seeds, optimizer and approval boundary."""

import math
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    names = ("campaign", "curriculum", "relay", "session_inventory", "stage_checkpoint", "strata")
    return SimpleNamespace(
        plan=import_module("rehearsal.plan"),
        content=import_module("rehearsal.content"),
        **{k: import_module("graph_supply." + k) for k in names},
    )


def test_rehearsal_never_spends_a_production_address(modules: Any) -> None:
    plan, campaign, curriculum, strata = (
        modules.plan,
        modules.campaign,
        modules.curriculum,
        modules.strata,
    )
    layout = plan.Layout()
    assert layout.counts == (981200, 16400, 2400)
    windows = list(layout.windows())
    assert sum(w.count for w in windows) == 1_000_000
    assert sum(strata.quotas(w.count)[("equal", 0, None)] for w in windows if w.stage == "A") > 0
    assert (
        sum(
            value
            for w in windows
            if w.stage == "A"
            for key, value in strata.quotas(w.count).items()
            if key[0] == "equal"
        )
        == 63778
    )
    with pytest.raises(ValueError, match="allocation"):
        curriculum.Layout(layout.counts, layout.seed)
    with pytest.raises(ValueError, match="allocation"):
        replace(layout, counts=(981000, 16600, 2400))
    with pytest.raises(ValueError, match="outside campaign"):
        campaign.start(windows[0].first)
    end = campaign.start(campaign.TABLES)
    for i, w in enumerate(windows):
        c = plan.case(w)
        assert w == layout.at(w.first)
        assert c.calibrated
        assert c.workers <= 61
        assert c.offset >= end if i == 0 else c.offset == end
        end = campaign.Ledger(c.offset, w.count, print).limit
    assert end <= 2**32
    with pytest.raises(ValueError, match="outside campaign"):
        campaign.Ledger(end, 200, print)


def test_late_inventory_and_earliest_pilot_are_bound(modules: Any) -> None:
    plan, session_inventory, relay = modules.plan, modules.session_inventory, modules.relay
    rows = plan.inventory("C")
    inv = session_inventory.Inventory(rows)
    inv.require_stage(plan.Layout())
    assert inv.count == 2400
    series = plan.chain("C", 0, 2)
    inv.verify(0, series)
    with pytest.raises(ValueError, match="exact start"):
        plan.chain("A", 200, 1)
    with pytest.raises(ValueError, match="unexpected rehearsal chain"):
        plan.chain("C", 1200, 2)
    wrong = relay.Series((replace(series.cases[0], seed=330),))
    with pytest.raises(ValueError, match="wrong window"):
        inv.verify(0, wrong)


def test_rehearsal_state_uses_real_muon_moments(tmp_path: Path, modules: Any) -> None:
    plan, stage_checkpoint = modules.plan, modules.stage_checkpoint
    plans, windows = plan.create("C", plan.inventory("C"), torch.device("cpu"))
    trainer = windows[True].trainer
    assert sum(p.numel() for w in windows.values() for p in w.trainer.net.parameters()) == 15313369
    assert not trainer.optimizer.state
    opt = trainer.optimizer
    one = next(trainer.net.parameters())
    initial = one.detach().clone()
    opt.prepare(1)
    one.grad = torch.ones_like(one)
    opt.step()
    assert opt.state
    assert not torch.equal(one, initial)
    entry = stage_checkpoint.save(tmp_path, trainer, trainer.watch, plans[True], step=1, cursor=1)
    assert entry["identity"]["optimizer"] == "muon-v2-fp32"
    _, fresh = plan.create("C", plan.inventory("C"), torch.device("cpu"))
    other = fresh[True].trainer
    assert stage_checkpoint.resume(tmp_path, other, plans[True]) == (1, 1)
    assert torch.equal(one.detach(), next(other.net.parameters()).detach())
    assert other.optimizer.state


def test_content_uniqueness_ignores_address_label_and_negative_zero(modules: Any) -> None:
    content = modules.content

    x = torch.linspace(-1, 1, 16, dtype=torch.float32).reshape(2, 4, 2).numpy()
    x[0, 0, 0] = 0.0
    data = x.copy()
    data[0, 0, 0] = -0.0
    seen = content.Unique()
    keys = seen.admit(x)
    assert len(set(keys)) == 2
    with pytest.raises(ValueError, match="duplicate"):
        seen.admit(data)
    other = content.Unique()
    with pytest.raises(ValueError, match="duplicate"):
        other.admit(x[[0, 0]])
    assert not other.seen
    assert keys == other.admit(data)
    assert math.copysign(1, float(data[0, 0, 0])) == -1
    with pytest.raises(ValueError, match="duplicate"):
        content.Unique([keys, keys])


def test_trained_graph_parts_must_be_contiguous(modules: Any) -> None:
    content = modules.content

    a = dict(group="typed", classes=2, address=100, slot=2)
    b = dict(a, origin=100, address=102, part=1, slot=3)
    c = dict(a, group="equal", address=103, slot=4)
    assert content.count([b, a, c]) == dict(equal=1, fits=1, additional=1, draws={2: 1})
    for bad in ([a, b, b], [b], [a, dict(b, part=4)], [a, dict(b, part=2)]):
        with pytest.raises(ValueError, match="repeated|missing|invalid"):
            content.count(bad)


def test_outlier_counter_matches_pinball_scale_and_leaves_targets_untouched(modules: Any) -> None:
    labels = torch.tensor([[0.5, 1.5], [1.0, 3.0]], dtype=torch.float32)
    batch = SimpleNamespace(
        support=torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]).numpy(),
        labels=labels.numpy(),
        records=[
            dict(classes=0, location=1, scale=0.5, address=125),
            dict(classes=0, location=1, scale=1e-6, address=126),
        ],
    )
    before = labels.clone()
    row = modules.content.tails(batch)
    assert row["max_abs_z"] == pytest.approx(2e6)
    assert row["zero_pinball"] == pytest.approx(250000.25)
    assert row["max_address"] == 126
    assert row["over_1k"] == 1
    assert torch.equal(before, labels)
    assert modules.content.tails(SimpleNamespace(records=[dict(classes=2)])) == {}
