"""Check the full-parameter Muon layout against independent packed matrices."""

import sys
from importlib import import_module
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.tabicl_train")
probe = import_module("mixture367.modal_reference")


def test_packed_update_and_vector_decay_match_matrices_and_restore(tmp_path: Path) -> None:
    spec = dict(probe.spec("paper-stage1"), profile="cpu", optimizer="muon-v2")
    net = train.build(spec, "cpu")
    opt = train.tabicl_optimization.build(net, spec)
    naming = dict(net.named_parameters())
    p = net.classification.row[0]
    blocks = [
        [p.q.weight, p.k.weight, p.v.weight],
        [p.q.bias, p.k.bias, p.v.bias],
        [p.norm.weight],
        [net.classification.classification.early.weight],
        [net.classification.cls],
        [net.classification.column[0].inducing],
    ]

    def packed(xs: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([x.detach().reshape(len(x), -1) for x in xs])

    matrices = [torch.nn.Parameter(packed(group)) for group in blocks]
    start = net.regression.cls.detach().clone()
    plain = torch.optim.Muon(
        matrices, lr=spec["lr"], momentum=0.9, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
    )
    rng = torch.Generator().manual_seed(7)
    for step in (1, 2, 3):
        opt.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in net.parameters())
        opt.prepare(step)
        rates = opt.rates(step)
        assert set(rates) == {"muon"}
        plain.param_groups[0]["lr"] = rates["muon"]
        for group, y in zip(blocks, matrices, strict=True):
            gs = [torch.randn(p.shape, generator=rng) for p in group]
            for p, g in zip(group, gs, strict=True):
                p.grad = g
            y.grad = packed(gs)
        opt.step()
        plain.step()  # pyright: ignore[reportUnknownMemberType]
        for group, y in zip(blocks, matrices, strict=True):
            torch.testing.assert_close(packed(group), y, atol=0, rtol=0)
        torch.testing.assert_close(net.regression.cls, start, atol=0, rtol=0)
        assert len(opt.state_dict()["muon"]["state"]) == len(matrices)
        if step == 1:
            path = tmp_path / "optimizer.pt"
            torch.save(opt.state_dict(), path)
            opt = train.tabicl_optimization.build(net, spec)
            opt.load_state_dict(torch.load(path, weights_only=True))
    opt.zero_grad(set_to_none=True)
    p0 = naming["classification.row.0.k.bias"]
    p0.grad = torch.ones_like(p0)
    with pytest.raises(ValueError, match="partial"):
        opt.step()
    with pytest.raises(ValueError, match="layout"):
        train.tabicl_optimization.build(net, dict(spec, v2_layout=False))


@pytest.mark.parametrize(("name", "seed"), [("v2-896-a", 36701), ("v2-896-b", 36702)])
def test_bounded_longer_reference_uses_the_same_lease_and_fixed_exposure(
    name: str, seed: int
) -> None:
    from decimal import Decimal

    settings = probe.spec(name)
    assert settings == dict(
        probe.spec("paper-stage1"),
        steps=896,
        interval=128,
        seed=seed,
        optimizer="muon-v2",
        loss_recipe="v2",
    )
    audit = dict(spec=settings, schedule={"publications": {}}, schedule_sha256="schedule")
    plan, _ = probe.plan_run(audit, "commit", False)
    assert plan["mode"] == "DRY_RUN"
    assert plan["updates"] == 896
    assert plan["seed"] == seed
    assert plan["seconds"] == 1800
    assert plan["timeout"] == 2100
    assert plan["diagnostic_only"] is True
    assert Decimal("1.98") < Decimal(plan["modeled_usd"]) < 2
    assert probe.exposure(settings) == {"steps": 896, "tables": 3584, "query_targets": 917504}
    assert probe.exposure(probe.spec("paper-stage1")) == {
        "steps": 200,
        "tables": 800,
        "query_targets": 204800,
    }
    for key, value in (("steps", 897), ("seed", 36703), ("batch", 8), ("optimizer", "muon")):
        with pytest.raises(ValueError, match="unexpected"):
            probe.plan_run(dict(audit, spec={**settings, key: value}), "commit", True)


@pytest.mark.parametrize("suffix", ["a", "b"])
def test_ten_thousand_tables_keep_the_same_inputs_per_step_and_budget(suffix: str) -> None:
    from decimal import Decimal

    previous = probe.spec("v2-896-" + suffix)
    settings = probe.spec("v2-2500-" + suffix)
    assert settings == dict(
        previous,
        steps=2500,
        interval=250,
        precision="bf16",
        checkpoint_above=96,
        optimizer="muon-v2-fp32",
        snapshot_step=896,
    )
    audit = dict(spec=settings, schedule={"publications": {}}, schedule_sha256="hash")
    plan, _ = probe.plan_run(audit, "commit", False)
    assert plan["mode"] == "DRY_RUN"
    assert plan["diagnostic_only"]
    assert plan["seconds"] == 1800
    assert plan["timeout"] == 2100
    assert Decimal("1.98") < Decimal(plan["modeled_usd"]) < 2
    assert probe.exposure(settings) == dict(steps=2500, tables=10000, query_targets=2560000)
    for key, value in (
        ("steps", 2501),
        ("precision", "fp32"),
        ("checkpoint_above", 512),
        ("optimizer", "muon-v2"),
        ("snapshot_step", 1250),
    ):
        with pytest.raises(ValueError, match="unexpected"):
            probe.plan_run(dict(audit, spec={**settings, key: value}), "commit", True)
