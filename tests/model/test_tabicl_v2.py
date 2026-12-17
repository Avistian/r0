"""One learned predictor, including masking, distributional training and I/O."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row, Target


def example(regression: bool = False) -> PredictorView:
    return PredictorView(
        "regression" if regression else "binary",
        (Feature("x", "continuous"),),
        tuple(Row(str(i), (float(i),)) for i in range(-10, 11) if i),
        (-1.0,) * 10 + (1.0,) * 10 if regression else ("a",) * 10 + ("b",) * 10,
        (Row("L", (-6.5,)), Row("R", (6.5,))),
        () if regression else ("a", "b"),
        None if regression else "declared",
    )


def small() -> model.TabICLv2:
    return model.TabICLv2(model.TabICLv2Config(profile="cpu"), rng=torch.Generator().manual_seed(7))


def test_published_dimensions_and_task_specific_models() -> None:
    assert model.TabICLv2Config().dimensions == (128, 8, 128, 3, 3, 12)
    for regression in (False, True):
        task = "regression" if regression else "classification"
        config = model.TabICLv2Config(task=task, profile="cpu")
        learner = model.TabICLv2(config, rng=torch.Generator().manual_seed(3))
        prediction = learner(example(regression))
        assert prediction.raw.shape == (2, 999 if regression else 10)
        with pytest.raises(ValueError, match="incompatible"):
            learner(example(not regression))


@pytest.mark.parametrize("regression", [False, True])
def test_query_visibility_and_exchangeable_context(regression: bool) -> None:
    view = example(regression)
    net = small()
    pred = net(view)
    assert pred.query_ids == view.query_ids
    alone = replace(view, queries=view.queries[:1])
    other = replace(view, queries=(*view.queries, Row("third", (1e5,))))
    reverse = replace(view, context=view.context[::-1], context_targets=view.context_targets[::-1])
    torch.testing.assert_close(pred.raw[:1], net(alone).raw, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(pred.raw, net(other).raw[:2], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(pred.raw, net(reverse).raw, rtol=1e-4, atol=1e-5)
    with pytest.raises(TypeError):
        net(object())


def test_classification_cross_entropy_uses_only_declared_classes() -> None:
    net = small()
    view = replace(example(), task_type="multiclass", classes=("b", "unused", "a"))
    result = net(view)
    assert result.classes == view.classes
    assert result.values.shape == (2, 3)
    torch.testing.assert_close(result.values.sum(-1), torch.ones(2))
    torch.testing.assert_close(
        model.tabicl_loss(result, ("a", "b")),
        -(result.values[0, 2].log() + result.values[1, 0].log()) / 2,
    )
    with pytest.raises(ValueError, match="ten classes"):
        net(replace(view, classes=tuple("abcdefghijk")))


def test_quantile_order_decoding_and_summed_pinball() -> None:
    net = small()
    output = net(example(True))
    assert output.quantiles is not None
    assert output.quantiles.shape == (2, 999)
    assert output.levels[0] == 0.001
    assert output.levels[-1] == 0.999
    assert torch.all(output.quantiles[:, 1:] >= output.quantiles[:, :-1])
    torch.testing.assert_close(output.values[:, 0], output.quantiles.mean(-1))
    # A negative unit residual in the first channel and a positive one in the last
    # should cost 0.999 each. Sorting before loss would change the channel pairing.
    raw = torch.zeros_like(output.raw)
    raw[:, 0] = 1
    raw[:, -1] = -1
    artificial = replace(output, raw=raw, target_location=2.0, target_scale=3.0)
    assert model.tabicl_loss(artificial, (2.0, 2.0)).item() == pytest.approx(1.998)
    with pytest.raises(ValueError, match="one target"):
        model.tabicl_loss(output, (0.0,))


def test_predictions_require_learned_head_and_backpropagate_through_all_stages() -> None:
    net = small()
    view = example()
    output = net(view)
    model.tabicl_loss(output, ("a", "b")).backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    gradients = dict(net.named_parameters())
    for name in (
        "group.weight",
        "classification.early.weight",
        "classification.late.weight",
        "column.0.inducing",
        "column.0.summarize.scale.base.2.weight",
        "row.0.q.weight",
        "icl.0.scale.gate.2.weight",
        "icl.1.v.weight",
    ):
        grad = gradients[name].grad
        assert grad is not None, name
        assert grad.isfinite().all(), name
        assert grad.abs().max() > 0, name
    with torch.no_grad():
        gradients["classification.head.2.weight"].zero_()
        gradients["classification.head.2.bias"].zero_()
    torch.testing.assert_close(net(view).values, torch.full((2, 2), 0.5))


def test_shared_backbone_learns_opposite_context_mappings() -> None:
    net = small()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    cases: list[tuple[PredictorView, tuple[Target, ...]]] = []
    for regression in (False, True):
        v = example(regression)
        y: tuple[Target, ...] = (-1.0, 1.0) if regression else ("a", "b")
        cases.extend([(v, y), (replace(v, context_targets=v.context_targets[::-1]), y[::-1])])
    for _ in range(50):
        opt.zero_grad()
        for v, y in cases:
            loss = model.tabicl_loss(net(v), y) / (4 if v.classes else 4 * 999)
            loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    for v, y in cases:
        held = replace(v, queries=(Row("left", (-4.75,)), Row("right", (4.75,))))
        pred = net(held)
        if v.classes:
            indices: list[int] = pred.values.argmax(1).tolist()
            assert tuple(v.classes[i] for i in indices) == y
        else:
            assert pred.values[:, 0].sign().tolist() == list(y)


def test_export_is_exact_rng_isolated_and_detects_tampering(tmp_path: Path) -> None:
    rng = torch.get_rng_state()
    net = small()
    path = tmp_path / "inference.npz"
    model.save_tabicl(net, path)
    restored = model.load_tabicl(path)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not restored.training
    for view in (example(), example(True)):
        torch.testing.assert_close(net(view).raw, restored(view).raw, rtol=0, atol=0)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["cls"] *= 0.0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="weights"):
        model.load_tabicl(path)


@pytest.mark.parametrize("profile", ["small", "medium"])
def test_intermediate_models_train_and_reload(
    profile: Literal["small", "medium"], tmp_path: Path
) -> None:
    config = model.TabICLv2Config(profile=profile)
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    n = sum(p.numel() for p in net.parameters())
    assert 1_000_000 < n < 5_000_000 if profile == "small" else 5_000_000 < n < 15_000_000
    for regression in (True, False):
        output = net(example(regression))
        targets: tuple[Target, ...] = (-1.0, 1.0) if regression else ("a", "b")
        model.tabicl_loss(output, targets).backward()  # pyright: ignore[reportUnknownMemberType]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    path = tmp_path / "weights.npz"
    model.save_tabicl(net, path)
    restored = model.load_tabicl(path)
    assert restored.config == config
    torch.testing.assert_close(restored(example()).raw, net(example()).raw)
