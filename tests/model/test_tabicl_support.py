"""Category identity, support and missingness through the single transformer."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
trainer = import_module("mixture367.tabicl_train")


def build() -> model.TabICLv2:
    return trainer.build(
        dict(task="shared", profile="cpu", seed=36701, init="labels", encoding="support"), "cpu"
    )


def lookup(reverse_names: bool = False) -> PredictorView:
    def name(i: int) -> str:
        return f"token-{399 - i if reverse_names else i:04d}"

    return PredictorView(
        "binary",
        (Feature("key", "categorical"),),
        tuple(Row(str(i), (name(i % 400),)) for i in range(800)),
        ("a", "b") * 400,
        (Row("A", (name(398),)), Row("B", (name(399),)), Row("C", ("new",)), Row("D", (None,))),
        ("a", "b"),
        "declared",
    )


def test_known_levels_beyond_256_remain_distinct_and_ignore_category_spelling() -> None:
    net = build()
    view = lookup()
    p = net(view)
    assert torch.dist(p.raw[0], p.raw[1]) > 1e-4
    assert torch.dist(p.raw[2], p.raw[3]) > 1e-4
    torch.testing.assert_close(p.raw, net(lookup(True)).raw, atol=1e-6, rtol=1e-5)
    one = replace(view, queries=view.queries[:1])
    torch.testing.assert_close(p.raw[:1], net(one).raw, atol=1e-5, rtol=1e-4)
    reversed_context = replace(
        view, context=view.context[::-1], context_targets=view.context_targets[::-1]
    )
    torch.testing.assert_close(p.raw, net(reversed_context).raw, atol=1e-5, rtol=1e-4)


def test_compact_and_string_views_agree_with_aliases_and_singletons() -> None:
    import numpy as np

    from r0.modules.episodes import CompactPredictorView

    view = lookup()
    # Different dictionary indices may hold the same category string.
    strings = tuple(f"token-{i % 400:04d}" for i in range(800)) + ("new",)
    values = np.asarray([*range(800), 798, 399, 800, 0], dtype=np.float64)[:, None]
    tags = np.full(values.shape, 3, np.uint8)
    tags[-1] = 0
    compact = CompactPredictorView(
        view.task_type,
        view.features,
        values,
        tags,
        strings,
        tuple(r.id for r in view.context + view.queries),
        view.context_count,
        view.context_targets,
        view.classes,
        view.class_provenance,
    )
    net = build()
    torch.testing.assert_close(net(view).raw, net(compact).raw, rtol=0, atol=0)
    for x in (view, compact):
        old = model.pack_input(x, net.packing, torch.device("cpu"))
        full = model.pack_input(x, net.packing, torch.device("cpu"), all_categories=True)
        torch.testing.assert_close(old.category[-4:, 0], torch.tensor([2, 2, 1, 0]))
        torch.testing.assert_close(full.category[-4:, 0], torch.tensor([401, 402, 1, 0]))


@pytest.mark.parametrize("regression", [False, True])
def test_query_isolation_with_missing_values_and_numeric_ties(regression: bool) -> None:
    v = PredictorView(
        "regression" if regression else "multiclass",
        (Feature("x", "continuous"), Feature("n", "categorical"), Feature("z", "continuous")),
        tuple(Row(str(i), (None if i == 0 else float(i % 3), str(i % 5), None)) for i in range(20)),
        tuple(float(i % 7) for i in range(20)) if regression else ("a", "b", "c", "a") * 5,
        (Row("q1", (1.0, "0", 5.0)), Row("q2", (0.25, None, None))),
        () if regression else ("a", "b", "c"),
        None if regression else "fixture",
    )
    net = build()
    y = net(v).raw
    extra = Row("extra", (1e20, "new", -1e20))
    changed = replace(v, queries=(extra, *v.queries[::-1]))
    other = net(changed)
    assert other.query_ids == ("extra", "q2", "q1")
    torch.testing.assert_close(y, other.raw[1:].flip(0), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        y[:1], net(replace(v, queries=v.queries[:1])).raw, atol=1e-5, rtol=1e-4
    )
    reverse = replace(v, context=v.context[::-1], context_targets=v.context_targets[::-1])
    torch.testing.assert_close(y, net(reverse).raw, atol=1e-5, rtol=1e-4)
    changed_context = replace(v, context_targets=v.context_targets[1:] + v.context_targets[:1])
    assert not torch.allclose(y, net(changed_context).raw)


def test_same_initial_trunk_and_no_bypass_of_trained_head(tmp_path: Path) -> None:
    net = build()
    reference = trainer.build(dict(task="shared", profile="cpu", seed=36701, init="labels"), "cpu")
    for k, v in reference.state_dict().items():
        torch.testing.assert_close(net.state_dict()[k], v, rtol=0, atol=0)
    v = lookup()
    loss = model.tabicl_loss(net(v), ("a", "b", "b", "b"))
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    params = dict(net.named_parameters())
    for name in (
        "support.local.weight",
        "support.reliable.weight",
        "support.meta.weight",
        "column.0.inducing",
        "row.0.out.weight",
        "icl.1.v.weight",
    ):
        grad = params[name].grad
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
        assert grad.abs().max() > 0, name
    path = tmp_path / "model.npz"
    model.save_tabicl(net, path)
    other = model.load_tabicl(path)
    assert other.config.encoding == "support"
    torch.testing.assert_close(net(v).raw, other(v).raw, rtol=0, atol=0)
    with torch.no_grad():
        params["classification.head.2.weight"].zero_()
        params["classification.head.2.bias"].zero_()
    torch.testing.assert_close(net(v).values, torch.full((4, 2), 0.5))


def test_group_means_exclude_self_and_do_not_mix_columns_or_queries() -> None:
    from r0.modules.model.lib.tabicl_support import peers

    # Group 3 in column 0 maps to 2 and 4, while in column 1 it maps to 4 and 9.
    keys = torch.tensor([[3, 4], [3, 3], [4, 3], [3, 3], [4, 1], [1, 1]])
    means, counts = peers(keys, torch.tensor([[2.0], [4.0], [9.0]]))
    torch.testing.assert_close(
        means[..., 0], torch.tensor([[4, 0], [2, 9], [0, 4], [3, 6.5], [9, 0], [0, 0]])
    )
    torch.testing.assert_close(
        counts, torch.tensor([[1.0, 0], [1, 1], [0, 1], [2, 2], [1, 0], [0, 0]])
    )
