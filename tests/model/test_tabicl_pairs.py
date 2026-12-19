"""Combinations with no marginal effect must remain visible through the tokenization."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
trainer = import_module("mixture367.tabicl_train")


def build(encoding: str = "pairs") -> model.TabICLv2:
    return trainer.build(
        dict(task="shared", profile="cpu", seed=36701, init="labels", encoding=encoding), "cpu"
    )


def equality(renamed: bool = False) -> PredictorView:
    keys = [(x, y) for x in range(3) for y in range(3)] * 16
    labels = tuple("same" if x == y else "other" for x, y in keys)
    names = ("b", "c", "a") if renamed else ("a", "b", "c")
    rows = tuple(Row(str(k), (names[x], str(y))) for k, (x, y) in enumerate(keys))
    return PredictorView(
        "binary",
        (Feature("first", "categorical"), Feature("second", "categorical")),
        rows,
        labels,
        (Row("s", (names[1], "1")), Row("d", (names[1], "0"))),
        ("same", "other"),
        "declared",
    )


def test_nominal_interaction_with_identical_marginals_is_visible() -> None:
    view = equality()
    single = build("support")(view)
    torch.testing.assert_close(single.raw[0], single.raw[1], rtol=0, atol=1e-5)
    net = build()
    result = net(view)
    assert torch.dist(result.raw[0], result.raw[1]) > 1e-4
    torch.testing.assert_close(result.raw, net(equality(True)).raw, rtol=1e-5, atol=1e-5)
    other = replace(view, queries=(*view.queries, Row("t", ("unseen", None))))
    torch.testing.assert_close(result.raw, net(other).raw[:2], rtol=1e-5, atol=1e-5)


def test_pair_gate_is_trainable_reloadable_and_still_uses_transformer(tmp_path: Path) -> None:
    net = build()
    view = equality()
    raw = net(view).raw
    model.tabicl_loss(net(view), ("same", "other")).backward()  # pyright: ignore[reportUnknownMemberType]
    params = dict(net.named_parameters())
    for name in ("support.gate", "support.local.weight", "row.0.out.weight", "icl.1.v.weight"):
        grad = params[name].grad
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
        assert grad.abs().max() > 0, name
    path = tmp_path / "pairs.npz"
    model.save_tabicl(net, path)
    restored = model.load_tabicl(path)
    assert restored.config.encoding == "pairs"
    torch.testing.assert_close(raw, restored(view).raw, atol=0, rtol=0)
    with torch.no_grad():
        params["classification.head.2.weight"].zero_()
        params["classification.head.2.bias"].zero_()
    torch.testing.assert_close(net(view).values, torch.full((2, 2), 0.5))


def test_high_cardinality_and_one_feature_keep_the_original_support_response() -> None:
    view = equality()
    levels = tuple(Row(str(k), (str(k % 40),)) for k in range(len(view.context)))
    only = replace(
        view,
        context=levels,
        features=view.features[:1],
        queries=(Row("s", ("39",)), Row("d", ("38",))),
    )
    single, pairs = build("support"), build()
    torch.testing.assert_close(single(only).raw, pairs(only).raw, rtol=0, atol=0)
    two = replace(
        view,
        context=tuple(Row(r.id, (r.values[0], str(i % 40))) for i, r in enumerate(view.context)),
        queries=(Row("s", ("a", "39")), Row("d", ("b", "38"))),
    )
    torch.testing.assert_close(single(two).raw, pairs(two).raw, rtol=0, atol=0)


def test_numeric_interaction_survives_query_extension_and_context_permutation() -> None:
    net = build()
    x = [(a, b) for a in range(-2, 3) for b in range(-2, 3)] * 4
    view = PredictorView(
        "regression",
        (Feature("x", "continuous"), Feature("y", "continuous")),
        tuple(Row(str(i), row) for i, row in enumerate(x)),
        tuple(float(a * b) for a, b in x),
        (Row("u", (2.0, -2.0)), Row("v", (-1.0, -2.0))),
        (),
        None,
    )
    expected = net(view)
    other = replace(
        view,
        context=view.context[::-1],
        context_targets=view.context_targets[::-1],
        queries=(Row("extra", (None, 1e5)), *view.queries[::-1]),
    )
    torch.testing.assert_close(expected.raw, net(other).raw[1:].flip(0), atol=1e-5, rtol=1e-4)
    flat = replace(view, context_targets=(12.0,) * len(x))
    assert torch.isfinite(net(flat).raw).all()
