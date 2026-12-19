"""Independent variable-width tasks share compute without sharing attention."""

from collections.abc import Sequence

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row, Target


def example(width: int, n: int, seed: int, *, context: int = 17, queries: int = 5) -> PredictorView:
    classes = tuple(map(str, range(n)))
    rows = tuple(
        Row(str(i), tuple(float(((i + seed) * (j + 1)) % 11) for j in range(width)))
        for i in range(context + queries)
    )
    labels: tuple[Target, ...] = tuple(
        classes[(i + seed) % n] if n else float((i + seed) % 7) for i in range(context)
    )
    return PredictorView(
        "regression" if not n else "binary" if n == 2 else "multiclass",
        tuple(Feature(str(j), "continuous") for j in range(width)),
        rows[:context],
        labels,
        rows[context:],
        classes,
        "fixture" if classes else None,
    )


def network(regression: bool) -> model.TabICLv2:
    cfg = model.TabICLv2Config(
        task="regression" if regression else "classification", profile="cpu", v2_layout=True
    )
    return model.TabICLv2(cfg, rng=torch.Generator().manual_seed(18))


def backward(net: model.TabICLv2, results: Sequence[model.Prediction]) -> dict[str, torch.Tensor]:
    net.zero_grad(set_to_none=True)
    total = torch.stack([r.raw.square().mean() for r in results]).mean()
    total.backward()  # pyright: ignore[reportUnknownMemberType]
    return {k: v.grad.clone() for k, v in net.named_parameters() if v.grad is not None}


@pytest.mark.parametrize("regression", [False, True])
def test_variable_width_tables_match_separate_predictions_and_all_gradients(
    regression: bool,
) -> None:
    net = network(regression)
    views = [
        example(w, 0 if regression else n, i)
        for i, (w, n) in enumerate(((3, 2), (7, 5), (3, 10), (1, 3)))
    ]
    serial = [net(x) for x in views]
    independent = backward(net, serial)
    batched = net.forward_tables(views)
    actual = backward(net, batched)
    assert set(actual) == set(independent) == set(dict(net.named_parameters()))
    for k in independent:
        torch.testing.assert_close(actual[k], independent[k], atol=2e-6, rtol=2e-5, msg=k)
    for x, y in zip(serial, batched, strict=True):
        assert x.classes == y.classes
        assert x.query_ids == y.query_ids
        assert x.target_location == y.target_location
        assert x.target_scale == y.target_scale
        torch.testing.assert_close(x.raw, y.raw, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(x.values, y.values, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("regression", [False, True])
def test_other_tables_and_query_rows_cannot_influence_a_prediction(regression: bool) -> None:
    net = network(regression)
    n = 0 if regression else 4
    a = example(3, n, 2)
    b = example(7, n, 3)
    # A different second table, with a different width, support and labels.
    c = example(11, n, 5)
    x = net.forward_tables([a, b])[0]
    y = net.forward_tables([c, a])[1]
    torch.testing.assert_close(x.raw, y.raw, atol=2e-6, rtol=2e-5)
    # Remove all but one query row from each table.
    first = net.forward_tables([example(3, n, 2, queries=1), example(7, n, 3, queries=1)])[0]
    torch.testing.assert_close(x.raw[:1], first.raw, atol=2e-6, rtol=2e-5)


def test_require_same_task_family_and_split_sizes_before_batching() -> None:
    net = network(False)
    a = example(4, 2, 0)
    for inputs in (
        [],
        [a, example(4, 0, 0)],
        [a, example(5, 2, 1, context=16)],
        [a, example(5, 2, 1, queries=2)],
        [example(4, 0, 0)],
        [example(4, 11, 0)],
    ):
        with pytest.raises(ValueError, match="batch"):
            net.forward_tables(inputs)
    other = model.TabICLv2(model.TabICLv2Config(profile="cpu"), rng=torch.Generator())
    with pytest.raises(ValueError, match="v2"):
        other.forward_tables([a])
