"""Matched batch interventions keep first-fit custody and original capture timing."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def source_graph(family: str = "lin", depth: int = 2):
    functions = p.JointFunctionPrior(
        functions=family, matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    batch = p.sample_batch_graph_pass(
        p.JointGraphRequest(
            p.LinearRecipe(
                rows=16, context_rows=8, features=1, active_features=1, signal_features=1
            ),
            tuple(() if i == 0 else (i - 1,) for i in range(depth)),
            (1,) * depth,
            ((0, 0),),
            ((depth - 1, 0),),
            calibration_rows=16,
            root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
            function_prior=functions,
        ),
        pipeline_prior=p.JointPipelinePrior(
            gaussian_noise=True,
            l2_normalization=False,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
        named_rng=np.random.default_rng(114),
        raw_rng=np.random.default_rng(115),
        calibration_rng=np.random.default_rng(116),
        fit_rng=np.random.default_rng(117),
    )
    return p.BatchGraphRecipe(batch, 37, 41)


@pytest.mark.parametrize("location", ["state", "readout", "state_and_readout"])
def test_batch_matched_hard_preserves_fits_and_capture_locations(tmp_path: Path, location: str):
    source = source_graph()
    original = asdict(source)
    before = p.generate_task(source, seed=37, task_id=41)
    recipe = p.BatchGraphIntervention(
        source, (p.HardIntervention(0, channels=(0,), values=(2.0,), location=location),)
    )
    pair = p.generate_batch_intervention_pair(recipe, seed=37, task_id=41)
    assert asdict(recipe.source) == original
    torch.testing.assert_close(pair.before.inputs, before.inputs, rtol=0, atol=0)
    if location == "state":
        torch.testing.assert_close(pair.after.inputs, before.inputs, rtol=0, atol=0)
    else:
        assert torch.all(pair.after.inputs == 2.0)
    if location == "readout":
        torch.testing.assert_close(pair.after.targets, before.targets, rtol=0, atol=0)
    else:
        assert not torch.equal(pair.after.scores, before.scores)
    torch.testing.assert_close(pair.after.context_indices, before.context_indices, rtol=0, atol=0)
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    assert p.recipe_from_dict(json.loads(saved.after.recipe_json)["recipe"]) == recipe
    if location == "state":
        trace = p.explain_generation(saved.after, [15, 0])
        assert trace["kind"] == "matched_batch_intervention"
        assert trace["rows"] == [15, 0]
        assert next(n for n in trace["nodes"] if n["id"] == "0-changed-state")["values"] == [
            [2.0],
            [2.0],
        ]


@pytest.mark.parametrize("family", ["lin", "tree"])
def test_batch_soft_replaces_function_and_retains_original_calibration(tmp_path: Path, family: str):
    source = source_graph(family, depth=3)
    original = asdict(source)
    changed = p.BatchGraphIntervention(
        source, (p.SoftIntervention(1, function=p.FrozenLinearFunction(((3.0,),))),)
    )
    pair = p.generate_batch_intervention_pair(changed, seed=37, task_id=41)
    assert asdict(changed.source) == original
    assert not torch.equal(pair.after.scores, pair.before.scores)
    torch.testing.assert_close(pair.after.inputs, pair.before.inputs, rtol=0, atol=0)
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    assert json.loads(g.load_causal_pair(tmp_path / "pair").card_json) == json.loads(pair.card_json)


def typed_source(category: str):
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    roots = p.JointRootPrior(families=("gaussian",), function=functions)
    batch = p.sample_typed_batch_graph_pass(
        p.ConvertedGraphRequest(
            p.AttachmentGraphPrior(nodes=3),
            ((),),
            ("no", "yes"),
            rows=16,
            context_rows=8,
            calibration_rows=16,
            width_prior=p.JointWidthPrior(low=1, high=2),
            root_prior=roots,
            function_prior=functions,
            converter_prior=p.CategoricalConverterPrior(
                modes=(category,), function=functions, embeddings=roots
            ),
            pipeline_prior=p.JointPipelinePrior(
                gaussian_noise=True,
                converter=p.JointNumericalConverterPrior(
                    allow_kumaraswamy=False, allow_activation=False
                ),
            ),
        ),
        named_rng=np.random.default_rng(1),
        raw_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
        fit_rng=np.random.default_rng(4),
    )
    return p.TypedBatchGraphRecipe(batch, 37, 41)


@pytest.mark.parametrize("category", ["softmax_disc", "neighbor_disc"])
def test_typed_batch_retains_category_fits_uniforms_and_native_targets(
    tmp_path: Path, category: str
):
    source = typed_source(category)
    targets = {span[0] for span in source.batch.plan.layout.spans[1]}
    node = next(i for i in range(len(source.batch.nodes)) if i not in targets)
    original = asdict(source)
    changed = p.BatchGraphIntervention(
        source, (p.HardIntervention(node, channels=(0,), values=(2.0,), location="state"),)
    )
    pair = p.generate_batch_intervention_pair(changed, seed=37, task_id=41)
    assert asdict(changed.source) == original
    assert pair.after.target_origin == pair.before.target_origin == "native-variable-v1"
    assert pair.after.feature_schema == pair.before.feature_schema
    assert pair.after.targets.dtype == torch.int64
    assert pair.after.probabilities is not None
    torch.testing.assert_close(pair.after.probabilities.sum(1), torch.ones(16, dtype=torch.float64))
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    assert p.recipe_from_dict(json.loads(saved.after.recipe_json)["recipe"]) == changed


def test_batch_policy_metadata_refuses_before_source_restore(monkeypatch: pytest.MonkeyPatch):
    source = source_graph()
    valid = p.BatchGraphIntervention(source, (p.HardIntervention(0, channels=(0,), values=(2.0,)),))
    raw = json.loads(json.dumps(asdict(valid)))

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("batch source restored before metadata refusal")

    monkeypatch.setattr(type(source.batch.initial[0]), "restore", forbidden)
    invalid_fields: tuple[tuple[str, Any], ...] = (("mode", "population"), ("interventions", []))
    for key, value in invalid_fields:
        invalid = {**raw, key: value}
        with pytest.raises(ValueError, match="matched|change"):
            p.recipe_from_dict(invalid)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(valid, seed=99, task_id=41)
    invalid = json.loads(json.dumps(raw))
    invalid["interventions"][0]["node"] = 1
    with pytest.raises(ValueError, match="target"):
        p.recipe_from_dict(invalid)
    with pytest.raises(ValueError, match="budget|limit"):
        p.recipe_from_dict(raw, limits=p.CausalLimits(working_bytes=200_000))


def test_batch_policy_rejects_tampered_first_fit_and_after_values():
    from dataclasses import replace

    source = source_graph()
    recipe = p.BatchGraphIntervention(
        source, (p.HardIntervention(0, channels=(0,), values=(2.0,)),)
    )
    raw = json.loads(json.dumps(asdict(recipe)))
    raw["source"]["batch"]["nodes"][0]["state"][0][0] += 1
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(raw)
    pair = p.generate_batch_intervention_pair(recipe, seed=37, task_id=41)
    with pytest.raises(ValueError, match="differ"):
        p.compare_causal_pair(pair.before, replace(pair.after, inputs=pair.after.inputs + 1))


def test_batch_intervention_saved_run_and_early_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from dataclasses import replace

    source = source_graph()
    recipe = p.BatchGraphIntervention(
        source, (p.HardIntervention(0, channels=(0,), values=(2.0,)),)
    )
    request = g.RunRequest(
        recipe, seed=37, start=41, count=1, max_seconds=20, max_bytes=8 * 1024**2
    )
    result = g.run_generation(request, tmp_path / "good")
    assert result.completed == 1
    assert result.failed == 0
    assert g.run_generation(request, tmp_path / "good").attempted == 0
    valid = p.generate_task(recipe, seed=37, task_id=41)
    result = g.run_generation(
        request, tmp_path / "bad", produce=lambda _: replace(valid, inputs=valid.inputs + 1)
    )
    assert result.failed == 1
    assert result.completed == 0

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("batch run header restored RNG before refusing identity")

    monkeypatch.setattr(type(source.batch.initial[0]), "restore", forbidden)
    for key, value in (("seed", 99), ("count", 2)):
        raw = json.loads(json.dumps(asdict(request)))
        raw[key] = value
        with pytest.raises(ValueError, match="identity|count"):
            g.request_from_dict(raw)


def test_batch_numeric_clamp_refuses_typed_category_and_duplicate_locations():
    source = typed_source("softmax_disc")
    category = source.batch.categories[0]
    with pytest.raises(ValueError, match="categorical|target"):
        p.BatchGraphIntervention(
            source,
            (
                p.HardIntervention(
                    category.node, channels=(category.fitted.converter.start,), values=(2.0,)
                ),
            ),
        )
    plain = source_graph()
    change = p.HardIntervention(0, channels=(0,), values=(2.0,))
    with pytest.raises(ValueError, match="overlap"):
        p.BatchGraphIntervention(plain, (change, change))
    with pytest.raises(ValueError, match="descendant"):
        p.BatchGraphIntervention(
            plain, (p.SoftIntervention(0, function=p.FrozenLinearFunction(((3.0,),))),)
        )


def test_failed_batch_counterfactual_preserves_original_fit_and_stream_custody():
    source = source_graph(depth=3)
    original = asdict(source)
    recipe = p.BatchGraphIntervention(
        source, (p.SoftIntervention(1, function=p.FrozenLinearFunction(((1e308,),))),)
    )
    with pytest.raises(ValueError, match="nonfinite|finite"):
        p.generate_task(recipe, seed=37, task_id=41)
    assert asdict(source) == original
