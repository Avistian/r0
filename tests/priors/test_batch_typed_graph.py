"""Typed batch descendants fit the actual converted, noisy ancestral population."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.categorical_converter import CONVERTER_MODES
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_root_realization import JointRootRealization
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation


def request(mode: str = "neighbor_disc") -> p.ConvertedGraphRequest:
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    return p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=3),
        (("a", "b", "c"), ()),
        ("no", "yes"),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        converter_prior=p.CategoricalConverterPrior(
            modes=(mode,),
            function=functions,
            embeddings=p.JointRootPrior(families=("gaussian",), function=functions),
        ),
        pipeline_prior=p.JointPipelinePrior(
            gaussian_noise=True,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
    )


def sample(mode: str = "neighbor_disc") -> p.TypedBatchGraphPass:
    return p.sample_typed_batch_graph_pass(
        request(mode),
        **{
            name: np.random.default_rng(i)
            for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
        },
    )


@pytest.mark.parametrize("mode", CONVERTER_MODES)
def test_all_typed_batch_modes_actual_parent_rows_and_capture_order(mode: str):
    graph = sample(mode)
    assert len(graph.inputs) == len(graph.targets) == 16
    assert any(node.parents for node in graph.plan.mechanisms.nodes)
    for i, node in enumerate(graph.nodes):
        mechanism = node.mechanism
        if isinstance(mechanism, JointRootRealization):
            value = torch.tensor(mechanism.outputs, dtype=torch.float64)
        else:
            parents = graph.plan.mechanisms.nodes[i].parents
            incoming = torch.cat(
                [
                    torch.tensor(graph.nodes[parent].state, dtype=torch.float64)
                    for parent in parents
                ],
                dim=1,
            )
            value = evaluate_admitted_function(mechanism.function, incoming)
        np.testing.assert_array_equal(node.calibration.sample, value.numpy())
        preprocessing = PipelineEvaluation(
            replace(node.pipeline, converters=()), i, None
        ).before_noise(value)
        evaluation = PipelineEvaluation(node.pipeline, i, None)
        state = evaluation.before_noise(value)
        for category in (c for c in graph.categories if c.node == i):
            converter = category.fitted.converter
            first, stop = converter.start, converter.stop
            np.testing.assert_array_equal(
                category.fitted.calibration.sample, preprocessing[:, first:stop]
            )
            uniforms = (
                torch.tensor(category.uniforms, dtype=torch.float64) if category.uniforms else None
            )
            emission = converter.apply(state[:, first:stop], uniforms=uniforms)
            np.testing.assert_array_equal(category.categories, emission.categories)
            np.testing.assert_array_equal(category.scores, emission.scores)
            state[:, first:stop] = emission.state
            assert category.fitted.version == "actual-batch-category-converter-realization-v1"
        # Verify final state uses structural innovation before node importance.
        noise = next(
            r
            for r in graph.raw[node.raw_start : node.raw_stop]
            if r.role == "typed-batch-structural-noise"
        )
        assert noise.shape == (16, len(node.state[0]))
        state, readout = evaluation.finish(
            state + node.plan.sigma * torch.tensor(noise.array(), dtype=torch.float64)
        )
        np.testing.assert_array_equal(node.state, state.numpy())
        np.testing.assert_array_equal(node.readout, readout.numpy())
        assert np.isfinite(node.state).all()
    assert p.typed_batch_graph_pass_from_dict(json.loads(json.dumps(asdict(graph)))) == graph


@pytest.mark.parametrize("field", ["state", "categories", "row_ids"])
def test_typed_batch_tampering_rejects(field: str):
    data = asdict(sample())
    if field == "state":
        data["nodes"][0]["state"] = tuple(
            tuple(v + 1 for v in row) for row in data["nodes"][0]["state"]
        )
    elif field == "categories":
        data["categories"][0]["categories"] = (0,) * 16
    else:
        data["row_ids"] = tuple(float(i) for i in range(16))
    with pytest.raises(ValueError, match="replay|identities"):
        p.typed_batch_graph_pass_from_dict(data)


def test_typed_batch_bad_geometry_rejects_before_rng_restore(monkeypatch: pytest.MonkeyPatch):
    data = asdict(sample())
    data["nodes"][0]["state"] = ()

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("must reject before restoring RNG")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="geometry"):
        p.typed_batch_graph_pass_from_dict(data)


def test_typed_batch_late_failure_rolls_back_four_streams(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.typed_batch_materialization as module

    streams = [np.random.default_rng(i) for i in range(4)]
    before = [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    original = module.function_record_cost

    def fail_late(value: Any, limits: p.CausalLimits):
        if isinstance(value, p.TypedBatchGraphPass):
            raise ValueError("late typed receipt failure")
        return original(value, limits)

    monkeypatch.setattr(module, "function_record_cost", fail_late)
    with pytest.raises(ValueError, match="late typed receipt failure"):
        p.sample_typed_batch_graph_pass(
            request("softmax_disc"),
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]


def test_typed_batch_row_mismatch_rejects_without_substitution():
    streams = [np.random.default_rng(i) for i in range(4)]
    before = [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
    with pytest.raises(ValueError, match="actual row count"):
        p.sample_typed_batch_graph_pass(
            replace(request(), calibration_rows=32),
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
    assert before == [json.dumps(s.bit_generator.state, sort_keys=True) for s in streams]
