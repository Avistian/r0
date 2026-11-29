"""Later populations retain first fits while roots, weights and innovations redraw."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_root_realization import JointRootRealization
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation


def first(typed: bool, mode: str = "meta", category: str = "softmax_disc", family: str = "lin"):
    functions = p.JointFunctionPrior(
        functions=family, matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    roots = p.JointRootPrior(families=("gaussian",), function=functions)
    pipeline = p.JointPipelinePrior(
        gaussian_noise=True,
        converter=p.JointNumericalConverterPrior(allow_kumaraswamy=False, allow_activation=False),
    )
    streams: dict[str, Any] = {
        name: np.random.default_rng(i)
        for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
    }
    if typed:
        return p.sample_typed_batch_graph_pass(
            p.ConvertedGraphRequest(
                p.AttachmentGraphPrior(nodes=3),
                (("a", "b", "c"), ()),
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
                pipeline_prior=pipeline,
                mode=mode,
            ),
            **streams,
        )
    return p.sample_batch_graph_pass(
        p.JointGraphRequest(
            p.LinearRecipe(
                rows=16, context_rows=8, features=1, signal_features=1, active_features=1
            ),
            ((), (0,)),
            (2, 1),
            ((0, 0),),
            ((1, 0),),
            calibration_rows=16,
            root_prior=roots,
            function_prior=functions,
            mode=mode,
        ),
        pipeline_prior=pipeline,
        **streams,
    )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("mode", ["local", "meta", "global"])
def test_two_later_passes_preserve_fits_and_exact_parent_population(typed: bool, mode: str):
    source = first(typed, mode)
    original = json.dumps(asdict(source), sort_keys=True)
    second = p.continue_batch_graph(source, rows=7)
    third = p.continue_batch_graph(second, rows=5)
    assert json.dumps(asdict(source), sort_keys=True) == original
    assert len(second.inputs) == 7
    assert len(third.inputs) == 5
    assert third.latest.initial == second.latest.final
    assert second.latest.initial == source.final
    assert second.latest.final != source.final
    for continued in (second, third):
        draw = continued.latest
        plans = (
            source.plan.mechanisms.nodes
            if isinstance(source, p.TypedBatchGraphPass)
            else source.plan.nodes
        )
        for i, (node, old) in enumerate(zip(draw.nodes, source.nodes, strict=True)):
            assert node.parameters.pipeline.stages == old.pipeline.stages
            assert node.parameters.pipeline.l2 == old.pipeline.l2
            assert node.parameters.pipeline.converters == old.pipeline.converters
            if node.root is not None:
                assert node.root != old.mechanism
                value = torch.tensor(node.root.outputs, dtype=torch.float64)
            else:
                assert not isinstance(old.mechanism, JointRootRealization)
                incoming = torch.cat(
                    [
                        torch.tensor(draw.nodes[j].state, dtype=torch.float64)
                        for j in plans[i].parents
                    ],
                    dim=1,
                )
                value = evaluate_admitted_function(old.mechanism.function, incoming)
            evaluation = PipelineEvaluation(node.parameters.pipeline, i, None)
            state = evaluation.before_noise(value)
            if isinstance(source, p.TypedBatchGraphPass):
                for capture in (c for c in draw.categories if c.node == i):
                    original_category = next(
                        c for c in source.categories if c.variable == capture.variable
                    )
                    converter = original_category.fitted.converter
                    uniform = (
                        torch.tensor(capture.uniforms, dtype=torch.float64)
                        if capture.uniforms
                        else None
                    )
                    emission = converter.apply(
                        state[:, converter.start : converter.stop], uniforms=uniform
                    )
                    np.testing.assert_array_equal(emission.categories, capture.categories)
                    state[:, converter.start : converter.stop] = emission.state
            noise = next(
                r
                for r in draw.raw
                if r.role == "structural-noise" and r.owner == (f"pass-{draw.index}", f"node-{i}")
            )
            state, readout = evaluation.finish(
                state + node.parameters.sigma * torch.tensor(noise.array(), dtype=torch.float64)
            )
            np.testing.assert_array_equal(state, node.state)
            np.testing.assert_array_equal(readout, node.readout)
    assert p.batch_continuation_from_dict(json.loads(json.dumps(asdict(third)))) == third


@pytest.mark.parametrize(
    "category",
    ["neighbor_id", "neighbor_disc", "neighbor_func", "neighbor_int", "softmax_id", "softmax_int"],
)
def test_continued_category_modes_keep_fitted_converter(category: str):
    source = first(True, category=category)
    result = p.continue_batch_graph(source, rows=4)
    assert len(result.targets) == 4
    assert len(result.scores) == 4
    result.validate_replay()


def test_bad_pass_identity_rejects_before_rng_restore(monkeypatch: pytest.MonkeyPatch):
    data = asdict(p.continue_batch_graph(first(False)))
    data["passes"][0]["index"] = 1.0

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("bad pass index must reject before RNG restore")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="identities"):
        p.batch_continuation_from_dict(data)


def test_changed_later_state_rejects():
    data = asdict(p.continue_batch_graph(first(True)))
    node = data["passes"][0]["nodes"][0]
    node["state"] = tuple(tuple(x + 1 for x in row) for row in node["state"])
    with pytest.raises(ValueError, match="replay"):
        p.batch_continuation_from_dict(data)


def test_failed_later_pass_leaves_source_and_recovery_identical(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.batch_continuation as module

    source = first(True)
    before = json.dumps(asdict(source), sort_keys=True)
    expected = p.continue_batch_graph(source)
    original = module.function_record_cost

    def fail(value: Any, limits: p.CausalLimits):
        if isinstance(value, p.BatchGraphContinuation):
            raise ValueError("late continuation failure")
        return original(value, limits)

    monkeypatch.setattr(module, "function_record_cost", fail)
    with pytest.raises(ValueError, match="late continuation failure"):
        p.continue_batch_graph(source)
    assert json.dumps(asdict(source), sort_keys=True) == before
    monkeypatch.setattr(module, "function_record_cost", original)
    assert p.continue_batch_graph(source) == expected


@pytest.mark.parametrize("family", ["quad", "gp", "tree", "disc", "em", "mlp", "prod"])
def test_continuation_retains_nonlinear_descendant_function(family: str):
    source = first(False, family=family)
    result = p.continue_batch_graph(source, rows=9)
    original = source.nodes[1].mechanism
    assert not isinstance(original, JointRootRealization)
    incoming = torch.tensor(result.latest.nodes[0].state, dtype=torch.float64)
    value = evaluate_admitted_function(original.function, incoming)
    node = result.latest.nodes[1]
    evaluation = PipelineEvaluation(node.parameters.pipeline, 1, None)
    state = evaluation.before_noise(value)
    noise = next(
        r
        for r in result.latest.raw
        if r.role == "structural-noise" and r.owner == ("pass-1", "node-1")
    )
    state, _ = evaluation.finish(
        state + node.parameters.sigma * torch.tensor(noise.array(), dtype=torch.float64)
    )
    np.testing.assert_array_equal(state, node.state)
    result.validate_replay()


@pytest.mark.parametrize("aggregation", ["sum", "product", "max", "logsumexp"])
def test_continuation_keeps_parent_composition(aggregation: str):
    template = first(False)
    assert isinstance(template, p.BatchGraphPass)
    request = replace(
        template.request, parents=((), (), (0, 1)), widths=(2, 2, 1), target=((2, 0),)
    )
    source = p.sample_batch_graph_pass(
        request,
        pipeline_prior=template.pipeline_prior,
        composition=p.ParentCompositionPrior(mode="aggregate", aggregation=aggregation),
        named_rng=np.random.default_rng(0),
        raw_rng=np.random.default_rng(1),
        calibration_rng=np.random.default_rng(2),
        fit_rng=np.random.default_rng(3),
    )
    result = p.continue_batch_graph(source, rows=5)
    retained = source.nodes[2].mechanism
    assert not isinstance(retained, JointRootRealization)
    incoming = torch.cat(
        [torch.tensor(node.state, dtype=torch.float64) for node in result.latest.nodes[:2]], dim=1
    )
    value = evaluate_admitted_function(retained.function, incoming)
    node = result.latest.nodes[2]
    evaluation = PipelineEvaluation(node.parameters.pipeline, 2, None)
    state = evaluation.before_noise(value)
    noise = next(
        r
        for r in result.latest.raw
        if r.role == "structural-noise" and r.owner == ("pass-1", "node-2")
    )
    state, _ = evaluation.finish(
        state + node.parameters.sigma * torch.tensor(noise.array(), dtype=torch.float64)
    )
    np.testing.assert_array_equal(node.state, state)
    result.validate_replay()
