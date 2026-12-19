"""An explicitly lower precision storage schedule retains full sized attention sequences."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest
import torch

from r0.modules import model


def test_bf16_grid_requires_bf16_autocast() -> None:
    rng = torch.Generator().manual_seed(509)
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True), rng=rng
    )
    x = torch.randn((1, 25, 11), generator=rng)
    y = torch.randint(0, 2, (1, 19), generator=rng)
    schedule = model.TableSchedule(8, 12, bf16_grid=True)
    with pytest.raises(ValueError, match="BF16 autocast"):
        net.forward_prepared_tables(x, y, schedule=schedule)


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_bf16_storage_keeps_parameter_gradients_and_losses_in_float32(
    classification: bool,
    checkpoint: bool,
) -> None:
    rng = torch.Generator().manual_seed(509)
    net = model.TabICLv2(
        model.TabICLv2Config(
            profile="small",
            task="classification" if classification else "regression",
            v2_layout=True,
        ),
        rng=rng,
    )
    x = torch.randn((2, 61, 23), generator=rng).requires_grad_()
    y = (
        torch.randint(0, 2, (2, 48), generator=rng)
        if classification
        else torch.randn((2, 48), generator=rng)
    )
    before = model.TableSchedule(8, 24, checkpoint, packed=True, pooled=True)
    after = model.TableSchedule(8, 24, checkpoint, packed=True, pooled=True, bf16_grid=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        normal = net.forward_prepared_tables(x, y, schedule=before)
    probe = torch.randn(normal.shape, generator=rng)
    params = [x, *net.parameters()]
    expected = torch.autograd.grad((normal * probe).sum(), params)
    kinds: list[torch.dtype] = []

    def observe(layer: Any, args: tuple[torch.Tensor, ...]) -> None:
        kinds.append(args[0].dtype)

    net.column[0].register_forward_pre_hook(observe)
    net.row[0].register_forward_pre_hook(observe)
    net.get_submodule("row.0.ff.1").register_forward_pre_hook(observe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        candidate = net.forward_prepared_tables(x, y, schedule=after)
    assert candidate.dtype == torch.float32
    actual = torch.autograd.grad((candidate * probe).sum(), params)
    assert all(t.dtype == torch.float32 for t in actual)
    assert all(torch.isfinite(t).all() for t in actual)
    assert set(kinds) == {torch.bfloat16}

    def norm(t: torch.Tensor) -> torch.Tensor:
        return t.square().sum().sqrt()

    gap = norm(candidate - normal) / norm(normal)
    baseline = torch.cat([v.flatten() for v in expected])
    err = norm(torch.cat([v.flatten() for v in actual]) - baseline) / norm(baseline)
    assert gap < 0.03
    assert err < 0.05


def test_case_pairs_share_inputs_and_recompute_only_at_tall_heights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    a100 = import_module("graph_supply.a100")
    gpu = import_module("graph_supply.gpu_budget")
    assert float(gpu.maximum_usd("storage")) < 2
    cases = a100.cases_for("storage")
    assert len(cases) == 12
    for i, base in enumerate(a100.stage_cases()):
        old, new = cases[2 * i : 2 * i + 2]
        assert a100.request(base) == a100.request(new) == a100.request(old)
        assert not old.bf16_grid
        assert new.bf16_grid
        assert old.pooled
        assert old.packed
        assert replace(old, bf16_grid=True, name=new.name) == new
        settings = a100.settings(new)["schedule"]
        assert settings.bf16_grid
        assert settings.recompute == (base.rows != 4096)
        assert (settings.rows, settings.columns) == (1024, base.column_tile or 512)


@pytest.mark.parametrize("classification", [True, False])
def test_precision_probe_measures_before_any_update_and_keeps_parameters(
    monkeypatch: pytest.MonkeyPatch,
    classification: bool,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    learner = import_module("graph_supply.learner")
    precision = import_module("graph_supply.precision")
    trainer = learner.Training(classification, device=torch.device("cpu"), profile="small")
    rng = torch.Generator().manual_seed(765)
    x = torch.randn(1, 45, 19, generator=rng)
    y = (
        torch.randint(0, 2, (1, 45), generator=rng)
        if classification
        else torch.randn(1, 45, generator=rng)
    )
    batch = learner.Tensors(x, y[:, :33], y[:, 33:])
    before = {k: v.clone() for k, v in trainer.net.state_dict().items()}
    options = model.TableSchedule(10, 25, True, packed=True, pooled=True, bf16_grid=True)
    stats = precision.compare(trainer, batch, options)
    assert 0 < stats["relative_predictions"] < 0.03
    assert 0 < stats["relative_gradients"] < 0.05
    assert stats["grid_dtype"] == "torch.bfloat16"
    assert stats["elements"] == sum(p.numel() for p in trainer.net.parameters())
    assert all(p.grad is None for p in trainer.net.parameters())
    assert all(torch.equal(v, before[k]) for k, v in trainer.net.state_dict().items())
    with pytest.raises(ValueError, match="BF16"):
        precision.compare(trainer, batch, replace(options, bf16_grid=False))


def test_storage_audit_demands_all_probes_and_measured_native_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    a100 = import_module("graph_supply.a100")
    audit = import_module("graph_supply_audit.precision")
    cases = a100.cases_for("storage")
    groups: dict[str, list[dict[str, Any]]] = {"precision": [], "resident": []}
    for c in cases:
        row = dict(
            name=c.name,
            parameters=1000,
            peak_gib=24.0 if c.bf16_grid else 29.0,
            seconds=4.2 if c.bf16_grid else 5.2,
            bf16_grid=c.bf16_grid,
        )
        groups["resident"].append(row)
        if c.bf16_grid:
            groups["precision"].append(
                dict(
                    name=c.name,
                    elements=1000,
                    initial_loss=1.2,
                    bf16_loss=1.21,
                    relative_predictions=0.01,
                    relative_gradients=0.003,
                    grid_dtype="torch.bfloat16",
                )
            )
    rows = audit.pairs(groups)
    assert len(rows) == 6
    assert rows[0]["speedup"] == pytest.approx(5.2 / 4.2)
    assert rows[0]["saved_gib"] == 5.0
    groups["precision"][2]["grid_dtype"] = "torch.float32"
    with pytest.raises(ValueError, match="precision"):
        audit.pairs(groups)
    groups["precision"].clear()
    with pytest.raises(ValueError, match="precision"):
        audit.pairs(groups)


def test_native_bf16_normalization_never_receives_mixed_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CUDA rejects a mixed affine dtype which can pass on a CPU.
    f = import_module("torch.nn.functional")
    normal = f.layer_norm
    seen: list[torch.Size] = []

    def strict(
        x: torch.Tensor,
        shape: Any,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        if x.dtype == torch.bfloat16 and not torch.is_autocast_enabled(x.device.type):
            seen.append(x.shape)
            assert weight is not None
            assert weight.dtype == x.dtype
            assert bias is None or bias.dtype == x.dtype
        return normal(x, shape, weight, bias, eps)

    monkeypatch.setattr(f, "layer_norm", strict)
    rng = torch.Generator().manual_seed(765)
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True), rng=rng
    )
    x = torch.randn(1, 21, 11, generator=rng)
    y = torch.randint(0, 2, (1, 16), generator=rng)
    schedule = model.TableSchedule(11, 21, False, packed=True, pooled=True, bf16_grid=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = net.forward_prepared_tables(x, y, schedule=schedule)
    assert seen
    gradients = torch.autograd.grad(out.square().mean(), tuple(net.parameters()))
    assert all(p.dtype == torch.float32 for p in net.parameters())
    assert all(g.dtype == torch.float32 for g in gradients)
