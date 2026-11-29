"""Source logit replacement is explicit and does not change v1 rejection/replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.generation import load_group, save_group

_SOURCE = "categorical-converter-source-logits-v1"
_PRIOR = "independent-category-converter-source-logits-prior-v1"


def _converter(mode: str = "softmax_disc") -> p.CategoricalConverter:
    return p.CategoricalConverter(
        "class",
        0,
        3,
        ("a", "b", "c"),
        mode,
        ((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0)),
        mean=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        bias=(0.0, 0.0, 0.0),
        factor=2.0,
    )


@pytest.mark.parametrize("mode", ["softmax_id", "softmax_disc", "softmax_int"])
def test_source_policy_replaces_only_nonfinite_logits_before_sampling(mode: str) -> None:
    old = _converter(mode)
    source = replace(old, version=_SOURCE)
    values = torch.tensor([[1e308, -1e308, 0.5]] * 3, dtype=torch.float64)
    uniforms = torch.tensor([0.1, 0.3, 0.9], dtype=torch.float64)
    with pytest.raises(ValueError, match="nonfinite converter logits"):
        old.apply(values, uniforms=uniforms)
    result = source.apply(values, uniforms=uniforms)
    # Raw logits (+inf, -inf, 1) become (0, 0, 1), NOT clipped extreme logits.
    expected = np.array([1.0, 1.0, np.e]) / (2 + np.e)
    np.testing.assert_allclose(result.probabilities.numpy(), np.tile(expected, (3, 1)))
    np.testing.assert_array_equal(result.scores.numpy(), [[0, 0, 1]] * 3)
    np.testing.assert_array_equal(result.categories.numpy(), [0, 1, 2])
    state = values if mode.endswith("_id") else torch.tensor(source.representatives)
    if mode.endswith("_int"):
        state = torch.tensor([[0.0] * 3, [1.0] * 3, [2.0] * 3])
    torch.testing.assert_close(result.state, state.to(torch.float64))
    assert source.logit_policy == "source-zero-nonfinite"
    assert old.logit_policy == "reject-nonfinite"
    finite = values.sign() / 4
    left, right = old.apply(finite, uniforms=uniforms), source.apply(finite, uniforms=uniforms)
    assert torch.equal(left.scores, right.scores)
    assert torch.equal(left.categories, right.categories)
    assert torch.equal(left.state, right.state)
    for invalid in (float("nan"), float("inf"), -float("inf")):
        malformed = finite.clone()
        malformed[0, 0] = invalid
        with pytest.raises(ValueError, match="finite matrix"):
            source.apply(malformed, uniforms=uniforms)


def _recipe(converter: p.CategoricalConverter) -> p.ConvertedCausalRecipe:
    # Finite graph output; only the converter's small scale causes overflow.
    converter = replace(converter, scale=(1e-308, 1e-308, 1.0))
    node = p.ConvertedCausalNode(
        p.FunctionalCausalNode(
            (),
            p.FrozenLinearFunction(((1.0,), (-1.0,), (1.0,), (1.0,))),
            p.JointRootBase("gaussian", 1),
        ),
        (converter,),
    )
    return p.ConvertedCausalRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            signal_features=1,
            active_features=1,
            task_type="multiclass",
            classes=3,
        ),
        (node,),
        (p.ConvertedReadout(0, channel=3),),
        p.ConvertedReadout(0, capture="class"),
    )


def test_source_policy_saved_task_replays_and_trace_names_policy(tmp_path: Path) -> None:
    recipe = _recipe(replace(_converter(), version=_SOURCE))
    task = p.generate_task(recipe, seed=31, task_id=9)
    assert torch.isfinite(task.scores).all()
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    replay = p.generate_task(restored, seed=31, task_id=9)
    assert replay.episode() == task.episode()
    archive = tmp_path / "source.zip"
    save_group(archive, [(9, task)], max_bytes=2_000_000)
    assert next(load_group(archive)).episode() == task.episode()
    trace = p.explain_generation(task, [15, 0, 15])
    assert trace["converter_logit_policies"] == {"0:class": "source-zero-nonfinite"}
    assert any(n["id"] == "pipeline-0-category-class-scores" for n in trace["nodes"])
    strict = replace(recipe.nodes[0].converters[0], version="categorical-converter-v1")
    with pytest.raises(ValueError, match="nonfinite converter logits"):
        p.generate_task(
            replace(recipe, nodes=(replace(recipe.nodes[0], converters=(strict,)),)),
            seed=31,
            task_id=9,
        )


@pytest.mark.parametrize("mode", ["softmax_id", "softmax_disc", "softmax_int", "neighbor_int"])
def test_sampled_source_policy_is_bound_in_complete_replay(mode: str) -> None:
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    prior = p.CategoricalConverterPrior(
        modes=(mode,),
        function=functions,
        embeddings=p.JointRootPrior(families=("gaussian",), function=functions),
        version=_PRIOR,
    )
    request = p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=2),
        ((),),
        ("no", "yes"),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        converter_prior=prior,
        pipeline_prior=p.JointPipelinePrior(
            channel_importance=False,
            l2_normalization=False,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
    )
    graph = p.sample_converted_graph(
        request,
        **{
            name: np.random.default_rng(i)
            for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
        },
    )
    expected = _SOURCE if mode.startswith("softmax") else "categorical-converter-v1"
    assert all(c.converter.version == expected for c in graph.converters)
    assert p.recipe_from_dict(asdict(graph)) == graph
    data = json.loads(json.dumps(asdict(graph)))
    data["request"]["converter_prior"]["version"] = "independent-category-converter-prior-v1"
    with pytest.raises(ValueError, match="replay|construction"):
        p.recipe_from_dict(data)


def test_source_version_cannot_silently_apply_to_neighbor_mode() -> None:
    with pytest.raises(ValueError, match="softmax"):
        p.CategoricalConverter(
            "class", 0, 1, ("a", "b"), "neighbor_disc", ((0.0,), (1.0,)), version=_SOURCE
        )


def test_source_standardizes_before_factor_to_avoid_spurious_overflow() -> None:
    source = replace(_converter(), version=_SOURCE, scale=(2.0, 2.0, 1.0))
    result = source.apply(
        torch.tensor([[1e308, -1e308, 0.5]], dtype=torch.float64),
        uniforms=torch.tensor([0.5], dtype=torch.float64),
    )
    torch.testing.assert_close(
        result.scores, torch.tensor([[1e308, -1e308, 1.0]], dtype=torch.float64), rtol=0, atol=0
    )
    torch.testing.assert_close(result.categories, torch.tensor([0]))
    torch.testing.assert_close(
        result.probabilities, torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    )


def test_source_replaces_nan_logits_from_finite_float32_inputs() -> None:
    # The public evaluator preserves caller dtype. These positive stored scales
    # underflow to zero in float32, so two finite zero inputs produce 0/0 logits.
    source = replace(_converter(), version=_SOURCE, scale=(1e-308, 1e-308, 1.0))
    values = torch.tensor([[0.0, 0.0, 0.5]], dtype=torch.float32)
    uniform = torch.tensor([0.9], dtype=torch.float32)
    result = source.apply(values, uniforms=uniform)
    torch.testing.assert_close(result.scores, torch.tensor([[0.0, 0.0, 1.0]]))
    np.testing.assert_allclose(
        result.probabilities.numpy()[0], np.array([1.0, 1.0, np.e]) / (2 + np.e), rtol=1e-6
    )
    torch.testing.assert_close(result.categories, torch.tensor([2]))
    with pytest.raises(ValueError, match="nonfinite converter logits"):
        replace(source, version="categorical-converter-v1").apply(values, uniforms=uniform)
