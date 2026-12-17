"""Class names and column positions must not change a predictive distribution."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.tabicl_train")


def build(encoding: str = "symmetric") -> model.TabICLv2:
    return train.build(
        dict(profile="cpu", task="shared", seed=36701, init="labels", encoding=encoding), "cpu"
    )


def table(*, regression: bool = False, balanced: bool = True) -> PredictorView:
    classes = ("black", "red", "white", "grey")
    rows = tuple(
        Row(str(i), (float(i % 5), float(i % 13) if i % 7 else None, f"id-{i % 9}", float(i // 4)))
        for i in range(84)
    )
    features = tuple(Feature(str(i), "categorical" if i == 2 else "continuous") for i in range(4))
    return PredictorView(
        "regression" if regression else "multiclass",
        features,
        rows[:72],
        tuple(
            float(i % 7) if regression else classes[i % 4 if balanced or i < 50 else 2]
            for i in range(72)
        ),
        rows[72:],
        () if regression else classes,
        None if regression else "declared",
    )


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("encoding", ["symmetric", "equivariant-pairs", "relative"])
def test_relabeling_permutations_preserve_predictions_and_gradients(
    balanced: bool, encoding: str
) -> None:
    net = build(encoding)
    view = table(balanced=balanced)
    names = ("4", "1", "3", "2")
    order = [2, 0, 3, 1]
    mapping = {k: names[order[i]] for i, k in enumerate(view.classes)}
    other = replace(
        view, classes=names, context_targets=tuple(mapping[str(v)] for v in view.context_targets)
    )
    base, changed = net(view), net(other)
    torch.testing.assert_close(base.values, changed.values[:, order], rtol=1e-4, atol=2e-6)
    y = tuple(view.classes[i % 4] for i in range(12))
    a = model.tabicl_loss(base, y)
    b = model.tabicl_loss(changed, tuple(mapping[k] for k in y))
    torch.testing.assert_close(a, b)
    a.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    gradients = {k: v.grad.clone() for k, v in net.named_parameters() if v.grad is not None}
    net.zero_grad(set_to_none=True)
    b.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    for k, v in net.named_parameters():
        if v.grad is not None:
            torch.testing.assert_close(v.grad, gradients[k], rtol=1e-3, atol=2e-5)
    for block in ("support.", "column.", "row.", "icl.", "readout."):
        assert any(k.startswith(block) and bool(g.abs().max() > 0) for k, g in gradients.items())


@pytest.mark.parametrize("regression", [True, False])
@pytest.mark.parametrize("encoding", ["symmetric", "equivariant-pairs", "relative"])
def test_only_context_and_own_values_matter(
    regression: bool, tmp_path: Path, encoding: str
) -> None:
    net = build(encoding).eval()
    v = table(regression=regression)
    perm = [2, 3, 1, 0]

    def move(row: Row) -> Row:
        return replace(row, values=tuple(row.values[j] for j in perm))

    w = replace(
        v,
        features=tuple(v.features[j] for j in perm),
        context=tuple(move(r) for r in reversed(v.context)),
        context_targets=v.context_targets[::-1],
        queries=(move(v.queries[0]),),
    )
    a, b = net(v), net(w)
    torch.testing.assert_close(a.values[:1], b.values, atol=2e-5, rtol=1e-4)
    if regression:
        assert a.quantiles is not None
        assert b.quantiles is not None
        torch.testing.assert_close(a.quantiles[:1], b.quantiles, atol=2e-5, rtol=1e-4)
    # A different assignment of context responses must still matter.
    different = net(replace(v, context_targets=v.context_targets[::-1]))
    assert not torch.allclose(a.values, different.values)
    path = tmp_path / "inference.npz"
    model.save_tabicl(net, path)
    restored = model.load_tabicl(path)
    assert restored.config.encoding == encoding
    assert torch.equal(restored(v).values, a.values)


def test_query_pool_crosses_row_attention_chunks_without_changing_results() -> None:
    net = build().eval()
    n = 217
    features = tuple(Feature(str(j), "continuous") for j in range(70))
    rows = tuple(
        Row(str(i), tuple(float(((i + 1) * (j + 1)) % 23) for j in range(70)))
        for i in range(n + 40)
    )
    v = PredictorView(
        "binary",
        features,
        rows[:n],
        tuple(str(i % 2) for i in range(n)),
        rows[n:],
        ("0", "1"),
        "declared",
    )
    with torch.inference_mode():
        baseline = net(v)
        assert len(baseline.query_ids) == 40
        for i in (0, 3, 4, 39):
            offset = net(replace(v, queries=(v.queries[i],)))
            torch.testing.assert_close(baseline.values[i], offset.values[0], rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("encoding", ["equivariant", "equivariant-pairs", "relative"])
def test_reflecting_target_units_reflects_quantile_distribution(encoding: str) -> None:
    net: model.TabICLv2 = train.build(
        dict(profile="cpu", task="shared", seed=36701, init="labels", encoding=encoding),
        "cpu",
    )
    base = table(regression=True)
    flipped = replace(base, context_targets=tuple(3 - 2 * float(y) for y in base.context_targets))
    a, b = net(base), net(flipped)
    assert a.quantiles is not None
    assert b.quantiles is not None
    torch.testing.assert_close(b.values, 3 - 2 * a.values, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(b.quantiles, 3 - 2 * a.quantiles.flip(1), rtol=2e-5, atol=2e-5)
    y = tuple(float(i) - 2 for i in range(len(base.queries)))
    loss = model.tabicl_loss(a, y)
    reverse = model.tabicl_loss(b, tuple(3 - 2 * t for t in y))
    torch.testing.assert_close(loss, reverse)
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    grads = {k: p.grad for k, p in net.named_parameters() if p.grad is not None}
    for path in (
        "readout.quantiles.",
        "readout.select.",
        "readout.query.",
        "icl.",
        "regression.head.",
    ):
        assert any(k.startswith(path) and bool(g.abs().max() > 0) for k, g in grads.items())
    assert all(bool(torch.isfinite(g).all()) for g in grads.values())


def test_tied_interaction_does_not_depend_on_the_first_column() -> None:
    from r0.modules.model.lib.preprocessing import pack
    from r0.modules.model.lib.tabicl_pairs import partners
    from r0.modules.model.lib.tabicl_support import group_ids

    net = build("equivariant-pairs")
    keys = [(a, b) for a in range(2) for b in range(2)] * 24
    features = tuple(Feature(k, "continuous") for k in ("a", "b", "b-copy"))
    rows = tuple(Row(str(i), (a, b, b)) for i, (a, b) in enumerate(keys))
    x = PredictorView(
        "binary",
        features,
        rows,
        tuple(str(a ^ b) for a, b in keys),
        (Row("q", (0, 1, 1)),),
        ("0", "1"),
        "declared",
    )
    p = pack(x, net.packing, torch.device("cpu"), all_categories=True)
    y = torch.nn.functional.one_hot(p.targets, 10).float()
    _, unique = partners(p, group_ids(p), y - y.mean(0), require_unique=True)
    assert torch.equal(unique, torch.tensor([False, True, True]))
    with torch.no_grad():
        output = net(x)
        assert output.values.shape == (1, 2)
        params = dict(net.named_parameters())
        params["readout.classifier.2.weight"].zero_()
        params["readout.classifier.2.bias"].zero_()
        torch.testing.assert_close(net(x).values, torch.full((1, 2), 0.5))


def test_contextual_relative_attention_is_learned_and_preserves_common_initialization() -> None:
    reference = build("equivariant-pairs")
    net = build("relative")
    shared = reference.state_dict()
    for key, tensor in shared.items():
        assert torch.equal(net.state_dict()[key], tensor)
    view = table()
    # Give one feature positive context agreement, so the learned slope
    # participates as well as the per-column and per-head parameters.
    labels = tuple(view.classes[(i % 5) % 4] for i in range(84))
    view = replace(view, context_targets=labels[:72])
    out = net(view)
    assert not torch.allclose(out.values, reference(view).values)
    loss = model.tabicl_loss(out, labels[72:])
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    learned = [p for k, p in net.named_parameters() if k not in shared]
    assert learned
    for param in learned:
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().max() > 0


def test_relative_attention_matches_direct_distances_with_unequal_feature_weights() -> None:
    from r0.modules.model.lib.tabicl_relative import compatibility

    x = torch.randn(17, 7, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    weights = torch.tensor([[2, 0, 0, 1, 0, 0, 0], [1, 2, 3, 5, 6, 8, 1]], dtype=x.dtype)
    differences = (x[12:, None] - x[None, :12]).square().sum(-1)
    direct = -torch.einsum("qcf,hf->hqc", differences, weights)
    actual = compatibility(x, weights, 12)
    torch.testing.assert_close(actual.softmax(-1), direct.softmax(-1))


@pytest.mark.parametrize("levels", [1, 8, 16, 17, 72])
def test_relative_attention_treats_nominal_names_as_arbitrary(levels: int) -> None:
    net = build("relative")
    v = table()

    def recode(i: int, r: Row, reverse: bool) -> Row:
        j = i % levels
        token = f"level-{levels - j if reverse else j:03}" if i < 72 else "new"
        return replace(r, values=(*r.values[:2], token, r.values[3]))

    def renamed(reverse: bool) -> PredictorView:
        return replace(
            v,
            context=tuple(recode(i, r, reverse) for i, r in enumerate(v.context)),
            queries=tuple(recode(72 if i == 0 else i, r, reverse) for i, r in enumerate(v.queries)),
        )

    torch.testing.assert_close(net(renamed(True)).values, net(renamed(False)).values)
