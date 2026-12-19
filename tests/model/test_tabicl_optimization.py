"""Isolation of initialization trials, learned weights and secondary validation."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row, Target

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
trainer = import_module("mixture367.tabicl_train")
validation = import_module("mixture367.mixture_validation")


def build(task: str = "shared", **options: Any) -> model.TabICLv2:
    return trainer.build(dict(task=task, profile="cpu", seed=36701, **options), "cpu")


def test_initialization_changes_only_requested_weights() -> None:
    base = build()
    assert model.weight_fingerprint(base) == model.weight_fingerprint(build(init="default"))
    zero = build(init="zero")
    scaled = build(init="scaled")
    aligned = build(init="aligned")
    assert set(base.state_dict()) == set(aligned.state_dict())
    for name, value in base.state_dict().items():
        residual = name.endswith((".out.weight", ".ff.3.weight"))
        torch.testing.assert_close(scaled.state_dict()[name], value * (0.1 if residual else 1))
        torch.testing.assert_close(zero.state_dict()[name], value * (0 if residual else 1))
        if not (name.startswith("icl.") and name.endswith(".k.weight")):
            torch.testing.assert_close(aligned.state_dict()[name], scaled.state_dict()[name])
    weights = dict(aligned.named_parameters())
    for i in range(len(aligned.icl)):
        key, query = (weights[f"icl.{i}.{part}.weight"] for part in ("k", "q"))
        torch.testing.assert_close(key, query)
        assert key.data_ptr() != query.data_ptr()
    with pytest.raises(ValueError, match="initialization"):
        build(init="other")


@pytest.mark.parametrize("task", ["shared", "classification", "regression"])
def test_label_basis_is_trainable_and_exports_without_new_inference_code(
    task: str, tmp_path: Path
) -> None:
    before = torch.get_rng_state()
    net = build(task, init="labels")
    assert torch.equal(before, torch.get_rng_state())
    assert model.weight_fingerprint(net) == model.weight_fingerprint(build(task, init="labels"))
    assert sum(p.numel() for p in net.parameters()) == sum(
        p.numel() for p in build(task).parameters()
    )
    assert all(p.requires_grad for p in net.parameters())
    rows = tuple(Row(str(i), (float(i),)) for i in range(-10, 10))
    views: list[PredictorView] = []
    for regression in (False, True):
        if task != "shared" and (task == "regression") != regression:
            continue
        view = PredictorView(
            "regression" if regression else "binary",
            (Feature("x", "continuous"),),
            rows[:16],
            (-1.0, 1.0) * 8 if regression else ("a", "b") * 8,
            rows[16:],
            () if regression else ("a", "b"),
            None if regression else "declared",
        )
        views.append(view)
        pred = net(view)
        targets: tuple[Target, ...] = (-1.0, 1.0) * 2 if regression else ("a", "b") * 2
        model.tabicl_loss(pred, targets).backward()  # pyright: ignore[reportUnknownMemberType]
    weights = dict(net.named_parameters())
    for name in (
        "group.weight",
        "column.0.broadcast.q.weight",
        "row.0.out.weight",
        "icl.1.v.weight",
        "icl.1.k.weight",
        "icl.1.q.weight",
    ):
        grad = weights[name].grad
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
        assert grad.abs().max() > 0, name
    # The two projections must be able to diverge after training.
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
    opt.step()  # pyright: ignore[reportUnknownMemberType]
    assert not torch.equal(weights["icl.1.q.weight"], weights["icl.1.k.weight"])
    path = tmp_path / "inference.npz"
    model.save_tabicl(net, path)
    loaded = model.load_tabicl(path)
    for view in views:
        torch.testing.assert_close(loaded(view).raw, net(view).raw, rtol=0, atol=0)


def test_query_spread_uses_total_variation_or_standardized_units() -> None:
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert validation.query_spread(model.Prediction(("1", "2"), ("a", "b"), x, x)) == 0.5
    y = torch.tensor([[2.0], [6.0]])
    assert validation.query_spread(model.Prediction(("1", "2"), (), y, y, target_scale=4.0)) == 0.5
    assert validation.query_spread(model.Prediction(("1",), (), y[:1], y[:1])) == 0


@pytest.mark.parametrize("regression", [False, True])
def test_activation_recomputation_keeps_gradients_and_restores_layout(regression: bool) -> None:
    net = build(init="labels")
    rows = tuple(Row(str(i), tuple(float((i + j) % 7) for j in range(17))) for i in range(20))
    view = PredictorView(
        "regression" if regression else "binary",
        tuple(Feature(str(j), "continuous") for j in range(17)),
        rows[:16],
        (-1.0, 1.0) * 8 if regression else ("a", "b") * 8,
        rows[16:],
        () if regression else ("a", "b"),
        None if regression else "declared",
    )
    targets: tuple[Target, ...] = (-1.0, 1.0) * 2 if regression else ("a", "b") * 2
    params = {k: id(p) for k, p in net.named_parameters()}
    before = net(view)
    trainer.objective(before, targets, "shared").backward()
    gradients = {k: p.grad for k, p in net.named_parameters()}
    net.zero_grad(set_to_none=True)
    with trainer.recompute(net):
        after = net(view)
        trainer.objective(after, targets, "shared").backward()
    torch.testing.assert_close(before.raw, after.raw, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        gradients, {k: p.grad for k, p in net.named_parameters()}, atol=1e-5, rtol=1e-4
    )
    with pytest.raises(RuntimeError, match="stop"), trainer.recompute(net):
        raise RuntimeError("stop")
    assert params == {k: id(p) for k, p in net.named_parameters()}
