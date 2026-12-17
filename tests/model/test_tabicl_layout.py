"""Compatibility with the released model's row positions and target encoders."""

import math
import random
import sys
from importlib import import_module
from pathlib import Path

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row
from r0.modules.model.lib.preprocessing import pack
from r0.modules.model.lib.tabicl_attention import rotate

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.tabicl_train")
probe = import_module("mixture367.modal_reference")


def test_row_rotations_match_half_pairs_at_base_100000() -> None:
    x = torch.zeros(1, 2, 5, 4)
    x[..., 0] = 1
    x[..., 3] = 1
    actual = rotate(x, v2_layout=True)
    for i in range(5):
        phase = i / math.sqrt(100000.0)
        expected = [math.cos(i), -math.sin(phase), math.sin(i), math.cos(phase)]
        torch.testing.assert_close(actual[0, 0, i], torch.tensor(expected))
    assert not torch.equal(actual, rotate(x))


def test_official_layout_is_separate_and_round_trips(tmp_path: Path) -> None:
    spec = probe.spec("paper-stage1")
    assert spec["v2_layout"] is True
    assert spec["init"] == "default"
    assert spec["gradient_clip"] == 10.0
    assert spec["lr_schedule"] == "cosine"
    assert spec["precision"] == "fp32"
    before = torch.get_rng_state()
    pair = train.build(dict(spec, profile="cpu"), "cpu")
    net = pair.classification
    assert net.classification.early.weight.shape == (16, 10)
    assert net.classification.late.bias.shape == (64,)
    assert net.row[0].v2_layout is True
    assert net.row[0].out.weight.abs().sum() > 0
    assert net.icl[0].scale.gate[-1].weight.abs().sum() == 0
    assert all(p.requires_grad for p in net.parameters())
    assert torch.equal(before, torch.get_rng_state())
    view = PredictorView(
        "binary",
        (Feature("x", "continuous"), Feature("y", "continuous")),
        tuple(Row(str(k), (float(k), float(k % 3))) for k in range(16)),
        ("a", "b") * 8,
        (Row("q", (0.25, 2.0)),),
        ("a", "b"),
        "fixture",
    )
    out = net(view)
    path = tmp_path / "net.npz"
    model.save_tabicl(net, path)
    replay = model.load_tabicl(path)
    assert replay.config == net.config
    torch.testing.assert_close(replay(view).raw, out.raw, rtol=0, atol=0)
    with pytest.raises(ValueError, match="layout"):
        train.build(dict(spec, profile="cpu", encoding="support"), "cpu")


def test_stage_one_schedule_and_gradient_limit() -> None:
    spec = probe.spec("paper-stage1")
    net = train.build(dict(spec, profile="cpu"), "cpu")
    opt = train.tabicl_optimization.build(net, spec)
    assert opt.rates(0)["muon"] == 0
    assert opt.rates(1)["muon"] == pytest.approx(0.0004)
    assert opt.rates(2)["muon"] == pytest.approx(0.0008)
    assert opt.rates(101)["muon"] == pytest.approx(0.00040005)
    assert opt.rates(200)["muon"] == pytest.approx(1e-7)
    for branch in [net.classification, net.regression]:
        branch.cls.grad = torch.ones_like(branch.cls) * 3
    norm = train.tabicl_specialists.clip(net, 10)
    assert norm > 10
    for branch in [net.classification, net.regression]:
        assert branch.cls.grad.norm().item() == pytest.approx(10)


def test_v2_triples_are_anchored_at_the_next_feature() -> None:
    config = model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True)
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    view = PredictorView(
        "binary",
        tuple(Feature(str(j), "continuous") for j in range(7)),
        tuple(Row(str(k), tuple(float((k + j) % 5) for j in range(7))) for k in range(16)),
        ("a", "b") * 8,
        (Row("q", tuple(map(float, range(7)))),),
        ("a", "b"),
        "fixture",
    )
    packed = pack(view, net.packing, torch.device("cpu"))
    expected = packed.numeric.clamp(-10, 10)
    seen: list[torch.Tensor] = []

    def capture(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        seen.append(args[0])

    hook = net.group.register_forward_pre_hook(capture)
    net(view)
    hook.remove()
    for j in range(7):
        torch.testing.assert_close(seen[0][:, j], expected[:, [(j + k) % 7 for k in (1, 2, 4)]])


def test_archived_pilot_and_v2_regression_use_distinct_pinball_reductions() -> None:
    config = model.TabICLv2Config(profile="cpu", task="regression", v2_layout=True)
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    view = PredictorView(
        "regression",
        (Feature("x", "continuous"),),
        tuple(Row(str(k), (float(k),)) for k in range(16)),
        tuple(map(float, range(16))),
        (Row("q", (1.0,)),),
        (),
        None,
    )
    pred = net(view)
    targets = (3.0,)
    total = model.tabicl_loss(pred, targets)
    torch.testing.assert_close(train.objective(pred, targets, "shared", separate=True), total)
    torch.testing.assert_close(train.objective(pred, targets, "shared"), total / 999)
    averaged = train.tabicl_specialists.v2_loss(pred, targets)
    torch.testing.assert_close(averaged, total / 999)
    averaged.backward()
    assert net.regression is not None
    gradient = net.regression.head[-1].bias.grad
    expected = (
        (pred.raw[0] > (3 - pred.target_location) / pred.target_scale).float()
        - torch.arange(1, 1000) / 1000
    ) / 999
    torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("classes", [2, 4, 10])
def test_v2_training_uses_all_ten_logits_and_inference_uses_the_declared_classes(
    classes: int,
) -> None:
    config = model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True)
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    labels = tuple(str(i) for i in range(classes))
    view = PredictorView(
        "binary" if classes == 2 else "multiclass",
        (Feature("x", "continuous"),),
        tuple(Row(str(k), (float(k),)) for k in range(20)),
        tuple(labels[i % classes] for i in range(20)),
        (Row("q", (1.0,)),),
        labels,
        "fixture",
    )
    pred = net(view)
    assert pred.values.shape == (1, classes)
    raw = pred.raw
    raw.retain_grad()
    loss = train.tabicl_specialists.v2_loss(pred, (labels[1],))
    torch.testing.assert_close(loss, -raw.log_softmax(-1)[0, 1])
    loss.backward()
    expected = raw.detach().softmax(-1)
    expected[0, 1] -= 1
    torch.testing.assert_close(raw.grad, expected)
    if classes < 10:
        assert loss > train.objective(pred, (labels[1],), "shared", separate=True)


@pytest.mark.parametrize("regression", [False, True])
def test_large_inference_bounds_column_batches_and_matches_training_forward(
    regression: bool,
) -> None:
    config = model.TabICLv2Config(
        profile="cpu", task="regression" if regression else "classification", v2_layout=True
    )
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    rng = random.Random(3)
    rows = tuple(Row(str(i), tuple(rng.gauss(0, 1) for _ in range(131))) for i in range(265))
    view = PredictorView(
        "regression" if regression else "binary",
        tuple(Feature(str(j), "continuous") for j in range(131)),
        rows[:256],
        tuple(float(i % 4) for i in range(256)) if regression else ("a", "b") * 128,
        rows[256:],
        () if regression else ("a", "b"),
        None if regression else "fixture",
    )
    expected = net(view).raw.detach()
    batches: list[int] = []

    def capture(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        batches.append(args[0].shape[0])

    hook = net.column[0].register_forward_pre_hook(capture)
    with torch.inference_mode():
        actual = net.eval()(view).raw
    hook.remove()
    assert sum(batches) == 131
    assert max(batches) * 265 <= 32768
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
