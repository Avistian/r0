"""Public-contract counterexamples, independent arithmetic and replay checks."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules.episodes import Episode, Feature, PredictorView, Row
from r0.modules.model import (
    InputMask,
    LearnerConfig,
    TinyLearner,
    replay_inspection,
    save_inspection,
)

# Model arithmetic is float32 even though original-unit decoding returns float64.
# Match the documented forward/replay tolerance, not assert_close dtype defaults.
FORWARD_RTOL = 1e-5
FORWARD_ATOL = 1e-6


def regression() -> PredictorView:
    return PredictorView(
        "regression",
        (Feature("x", "continuous"),),
        (Row("c0", (0.0,)), Row("c1", (2.0,))),
        (10.0, 14.0),
        (Row("q0", (1.0,)), Row("q1", (3.0,))),
        (),
        None,
    )


def learner() -> TinyLearner:
    return TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(31)).eval()


def test_original_units_quantiles_and_trainable_outputs() -> None:
    model = learner()
    result = model.forward(regression())
    assert result.target_location == 12
    assert result.target_scale == 2
    assert result.levels == tuple(i / 20 for i in range(1, 20))
    assert result.quantiles is not None
    assert bool((result.quantiles[:, 1:] >= result.quantiles[:, :-1]).all())
    torch.testing.assert_close(result.values[:, 0], result.quantiles[:, 9])
    torch.testing.assert_close(result.quantiles, (result.raw.double() * 2 + 12).sort(-1).values)
    shifted = replace(regression(), context_targets=(130.0, 142.0))
    torch.testing.assert_close(
        model.forward(shifted).values, result.values * 3 + 100, rtol=FORWARD_RTOL, atol=FORWARD_ATOL
    )
    result.raw.square().mean().backward()  # pyright: ignore[reportUnknownMemberType]
    assert model.numeric.weight.grad is not None
    assert bool(torch.isfinite(model.numeric.weight.grad).all())
    assert float(model.numeric.weight.grad.abs().sum()) > 0


def test_padding_is_removed_before_statistics_and_feature_grouping() -> None:
    model = learner()
    view = regression()
    padded = replace(
        view,
        features=view.features + (Feature("padding", "continuous"),),
        context=tuple(Row(r.id, r.values + (1e300,)) for r in view.context)
        + (Row("pad-c", (1e300, 1e300)),),
        context_targets=view.context_targets + (1e300,),
        queries=tuple(Row(r.id, r.values + (1e300,)) for r in view.queries)
        + (Row("pad-q", (1e300, 1e300)),),
    )
    mask = InputMask((True, True, False), (True, True, False), (True, False))
    expected = model.forward(view)
    torch.testing.assert_close(
        model.forward(padded, mask).values, expected.values, rtol=FORWARD_RTOL, atol=FORWARD_ATOL
    )
    assert model.forward(padded, mask).query_ids == ("q0", "q1")
    with pytest.raises(ValueError, match="mask"):
        model.forward(padded, InputMask(features=(False, False)))


def test_query_permutation_duplication_chunking_and_ragged_batch() -> None:
    model = learner()
    view = regression()
    expected = model.forward(view).values
    reversed_result = model.forward(replace(view, queries=view.queries[::-1])).values
    torch.testing.assert_close(
        reversed_result.flip(0), expected, rtol=FORWARD_RTOL, atol=FORWARD_ATOL
    )
    doubled = replace(view, queries=(view.queries[0], replace(view.queries[0], id="copy")))
    copies = model.forward(doubled).values
    torch.testing.assert_close(copies[0], copies[1], rtol=FORWARD_RTOL, atol=FORWARD_ATOL)
    chunks = [replace(view, queries=(q,)) for q in view.queries]
    result = model.forward_batch(chunks)
    torch.testing.assert_close(
        torch.cat([p.values for p in result]), expected, rtol=FORWARD_RTOL, atol=FORWARD_ATOL
    )
    with pytest.raises(ValueError, match="one mask"):
        model.forward_batch(chunks, [])


def test_typed_missing_zero_categories_and_exact_timestamp_centering() -> None:
    model = learner()
    view = replace(
        regression(),
        features=(
            Feature("x", "continuous"),
            Feature("cat", "categorical"),
            Feature("ordinal", "ordinal", ("low", "medium", "high")),
            Feature("time", "timestamp", unit="ns", timezone="UTC"),
        ),
        context=(Row("c0", (0.0, "a", "low", 10**18)), Row("c1", (None, "b", "high", 10**18 + 2))),
        queries=(
            Row("q0", (0.0, "unseen", "medium", 10**18 + 1)),
            Row("q1", (None, None, None, None)),
        ),
    )
    trace = model.inspect(view).tensors
    assert trace["state"][:, 0].numpy().tolist() == [0, 1, 0, 1]
    assert trace["category"][:, 1].numpy().tolist() == [3, 4, 1, 0]
    assert trace["numeric"][:, 3].numpy().tolist() == [-1.0, 1.0, 0.0, 0.0]
    assert trace["numeric"][:, 2].numpy().tolist() == [-1.0, 1.0, 0.0, 0.0]
    assert not torch.equal(trace["embedded_cells"][2], trace["embedded_cells"][3])


def test_rare_categories_are_distinct_from_unknown_and_context_order_independent() -> None:
    model = TinyLearner(
        LearnerConfig(category_capacity=1), rng=torch.Generator().manual_seed(0)
    ).eval()
    view = replace(
        regression(),
        features=(Feature("cat", "categorical"),),
        context=(Row("c0", ("a",)), Row("c1", ("b",))),
        queries=(Row("q0", ("b",)), Row("q1", ("z",))),
    )
    assert model.inspect(view).tensors["category"][:, 0].numpy().tolist() == [3, 2, 2, 1]
    reversed_view = replace(
        view, context=view.context[::-1], context_targets=view.context_targets[::-1]
    )
    torch.testing.assert_close(
        model.forward(view).values,
        model.forward(reversed_view).values,
        rtol=FORWARD_RTOL,
        atol=FORWARD_ATOL,
    )


@pytest.mark.parametrize(
    "context",
    [(None, None), (7.0, 7.0), (-1e308, 1e308)],
    ids=["all-missing", "constant", "extreme-finite"],
)
def test_all_missing_constant_and_extreme_context_do_not_use_queries(
    context: tuple[float | None, float | None],
) -> None:
    model = learner()
    view = replace(regression(), context=tuple(Row(f"c{i}", (x,)) for i, x in enumerate(context)))
    trace = model.inspect(view)
    alone = model.inspect(replace(view, queries=view.queries[:1]))
    assert trace.preprocessing == alone.preprocessing
    torch.testing.assert_close(
        trace.tensors["numeric"][: len(view.context) + 1],
        alone.tensors["numeric"],
        rtol=0,
        atol=0,
    )
    assert trace.tensors["icl.0.weights"].shape[-1] == len(view.context)
    torch.testing.assert_close(
        trace.prediction.values[:1],
        alone.prediction.values,
        rtol=FORWARD_RTOL,
        atol=FORWARD_ATOL,
    )
    assert bool(torch.isfinite(trace.tensors["numeric"]).all())

    extreme = replace(regression(), queries=(Row("q0", (1e308,)),))
    trace = model.inspect(extreme)
    assert trace.tensors["numeric"][-1, 0] == 1e4
    assert "q0" in str(trace.preprocessing)


def test_query_targets_cannot_enter_prediction() -> None:
    view = regression()
    episode = Episode(
        "source",
        "episode",
        view.task_type,
        view.features,
        view.context,
        view.context_targets,
        view.queries,
        (0.0, 0.0),
    )
    changed = replace(episode, query_targets=(1e300, -1e300))
    model = learner()
    torch.testing.assert_close(
        model.forward(episode.predictor_view()).values,
        model.forward(changed.predictor_view()).values,
    )
    with pytest.raises(TypeError, match="PredictorView"):
        model.forward(episode)  # type: ignore[arg-type]


def test_inspected_attention_and_head_match_independent_scalar_calculation() -> None:
    inspection = learner().inspect(regression())
    tensors = inspection.tensors
    q = tensors["icl.0.q"][0, 2].numpy().tolist()
    keys = tensors["icl.0.k"][0].numpy().tolist()
    values = tensors["icl.0.v"][0].numpy().tolist()
    scores = [sum(a * b for a, b in zip(q, key, strict=True)) / math.sqrt(len(q)) for key in keys]
    terms = [math.exp(score - max(scores)) for score in scores]
    weights = [term / sum(terms) for term in terms]
    expected = sum(weight * value[0] for weight, value in zip(weights, values, strict=True))
    assert float(tensors["icl.0.readout"][0, 2, 0]) == pytest.approx(expected, abs=1e-6)
    h = tensors["head.hidden"][0].numpy().tolist()
    w = tensors["head.weight"][0].numpy().tolist()
    expected_head = sum(a * b for a, b in zip(h, w, strict=True)) + float(tensors["head.bias"][0])
    assert float(tensors["head.raw"][0, 0]) == pytest.approx(expected_head, abs=1e-5)
    assert tensors["visibility"].numpy().tolist() == [[True, True, False, False]] * 4


def test_inspection_replay_and_tamper_detection(tmp_path: Path) -> None:
    model = learner()
    path = tmp_path / "inspection"
    expected = save_inspection(model, regression(), path)
    torch.testing.assert_close(
        replay_inspection(path).prediction.values, expected.prediction.values
    )
    (path / "input.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        replay_inspection(path)


def test_caps_and_config_errors_are_explicit() -> None:
    with pytest.raises(ValueError, match="divisible"):
        LearnerConfig(cell_heads=3)
    with pytest.raises(ValueError, match="32"):
        LearnerConfig(max_classes=33)
    with pytest.raises(ValueError, match="ceiling"):
        LearnerConfig(cell_width=1024)
    model = learner()
    too_many = replace(regression(), queries=tuple(Row(f"q{i}", (1.0,)) for i in range(5)))
    with pytest.raises(ValueError, match="caps"):
        model.forward(too_many)
    classes = tuple(f"k{i}" for i in range(33))
    view = replace(
        regression(),
        task_type="multiclass",
        context_targets=("k0", "k0"),
        classes=classes,
        class_provenance="declared",
    )
    with pytest.raises(ValueError, match="class count"):
        model.forward(view)


def test_rendered_inspection_excludes_masked_rows_and_features() -> None:
    from r0.modules.model import inspection_html

    model = learner()
    view = regression()
    padded = replace(
        view,
        context=view.context + (Row("excluded-padding-row", (1e300,)),),
        context_targets=view.context_targets + (1e300,),
    )
    report = model.inspect(padded, InputMask(context=(True, True, False)))
    page = inspection_html(report, model.config)
    assert "excluded-padding-row" not in page
    assert "C=2, Q=2, F=1" in page
