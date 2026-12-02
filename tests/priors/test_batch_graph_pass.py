"""Batch-fitted DAGs must use the same actual ancestral rows throughout the pass."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_root_realization import JointRootRealization
from r0.modules.priors.lib.joint_tree_realization import JointTreeFunctionRealization
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.parent_function_realization import ParentFunctionRealization


def _request(family: str = "lin") -> p.JointGraphRequest:
    functions = p.JointFunctionPrior(
        functions=family, frequencies=4, matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    return p.JointGraphRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, active_features=1, signal_features=1),
        ((), (), (0, 1), (2,)),
        (2, 1, 2, 1),
        ((0, 0),),
        ((3, 0),),
        calibration_rows=16,
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
    )


def _sample(request: p.JointGraphRequest, **kwargs: Any) -> p.BatchGraphPass:
    return p.sample_batch_graph_pass(
        request,
        **kwargs,
        named_rng=np.random.default_rng(114),
        raw_rng=np.random.default_rng(115),
        calibration_rng=np.random.default_rng(116),
        fit_rng=np.random.default_rng(117),
    )


def _pipeline() -> p.JointPipelinePrior:
    return p.JointPipelinePrior(
        gaussian_noise=True,
        l2_normalization=False,
        converter=p.JointNumericalConverterPrior(allow_kumaraswamy=False, allow_activation=False),
    )


@pytest.mark.parametrize("family", ["lin", "quad", "gp", "tree", "disc", "em", "mlp", "prod"])
def test_batch_graph_functions_fit_actual_final_parents_and_replay(family: str) -> None:
    result = _sample(_request(family), pipeline_prior=_pipeline())
    assert result.row_ids == tuple(range(16))
    for i in (2, 3):
        node = result.nodes[i]
        parents = np.concatenate([result.nodes[j].state for j in result.request.parents[i]], axis=1)
        fitted = getattr(node.mechanism, "calibration", None)
        if fitted is not None:
            np.testing.assert_array_equal(fitted.sample, parents)
        assert not isinstance(node.mechanism, JointRootRealization)
        value = p.evaluate_frozen_function(node.mechanism.function, torch.tensor(parents))
        np.testing.assert_array_equal(node.calibration.sample, value.numpy())
    # All root values are actual rows, rather than a discarded calibration population.
    for i in (0, 1):
        node = result.nodes[i]
        assert isinstance(node.mechanism, JointRootRealization)
        np.testing.assert_array_equal(node.calibration.sample, node.mechanism.outputs)
    np.testing.assert_array_equal(result.inputs, np.asarray(result.nodes[0].readout)[:, :1])
    np.testing.assert_array_equal(result.scores, result.nodes[3].readout)
    assert p.batch_graph_pass_from_dict(json.loads(json.dumps(asdict(result)))) == result


def test_batch_captures_precede_noise_and_descendants_use_post_noise_state() -> None:
    result = _sample(_request(), pipeline_prior=_pipeline())
    for i, node in enumerate(result.nodes):
        evaluation = PipelineEvaluation(node.pipeline, i, None)
        before = evaluation.before_noise(torch.tensor(node.calibration.sample, dtype=torch.float64))
        draw = next(
            r
            for r in result.raw[node.raw_start : node.raw_stop]
            if r.role == "batch-structural-noise"
        )
        expected_state, expected_readout = evaluation.finish(
            before + node.plan.sigma * torch.tensor(draw.array())
        )
        np.testing.assert_array_equal(node.state, expected_state.numpy())
        np.testing.assert_array_equal(node.readout, expected_readout.numpy())
    assert not np.array_equal(
        np.asarray(result.nodes[0].state)[:, 0], np.asarray(result.nodes[0].readout)[:, 0]
    )


@pytest.mark.parametrize("aggregation", ["sum", "product", "max", "logsumexp"])
def test_batch_parent_compositions_fit_one_shared_actual_population(aggregation: str) -> None:
    result = _sample(
        _request("tree"),
        pipeline_prior=_pipeline(),
        composition=p.ParentCompositionPrior(mode="aggregate", aggregation=aggregation),
    )
    node = result.nodes[2]
    assert isinstance(node.mechanism, ParentFunctionRealization)
    for child, parent in zip(node.mechanism.children, (0, 1), strict=True):
        assert isinstance(child, JointTreeFunctionRealization)
        np.testing.assert_array_equal(child.calibration.sample, result.nodes[parent].state)
    result.validate_replay()


def test_batch_decoder_rejects_rows_before_snapshot_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = asdict(_sample(_request(), pipeline_prior=_pipeline()))
    data["row_ids"] = tuple(reversed(data["row_ids"]))

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("geometry must be checked before restoring state")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="row identities"):
        p.batch_graph_pass_from_dict(data)


@pytest.mark.parametrize("field", ["state", "readout", "calibration", "raw", "final"])
def test_batch_graph_full_replay_rejects_tampering(field: str) -> None:
    data = json.loads(json.dumps(asdict(_sample(_request(), pipeline_prior=_pipeline()))))
    if field in ("state", "readout"):
        data["nodes"][2][field][0][0] += 1
    elif field == "calibration":
        data["nodes"][2][field]["sample"][0][0] += 1
    elif field == "raw":
        data["raw"][0]["role"] = "tampered"
    else:
        data["final"][0]["digest"] = "0" * 64
    with pytest.raises(ValueError, match="replay"):
        p.batch_graph_pass_from_dict(data)


def test_late_batch_graph_failure_rolls_back_all_four_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from r0.modules.priors.lib import batch_graph_materialization as implementation

    original = implementation.fit_pipeline_population
    calls = 0

    def fail_second(*args: Any, **kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("second node fit failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(implementation, "fit_pipeline_population", fail_second)
    streams: dict[str, Any] = {
        name: np.random.default_rng(i)
        for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
    }
    before = json.dumps([rng.bit_generator.state for rng in streams.values()])
    with pytest.raises(ValueError, match="second node"):
        p.sample_batch_graph_pass(_request(), pipeline_prior=_pipeline(), **streams)
    assert calls == 2
    assert json.dumps([rng.bit_generator.state for rng in streams.values()]) == before


@pytest.mark.parametrize("problem", ["rows", "channels", "noise", "budget"])
def test_batch_graph_rejects_ambiguous_or_over_budget_requests(problem: str) -> None:
    request = _request()
    if problem == "rows":
        request = replace(request, calibration_rows=8)
    elif problem == "channels":
        request = replace(request, observed=((0, 1),))
    elif problem == "noise":
        request = replace(request, noise=tuple(p.JointGraphNoise() for _ in request.widths))
    else:
        request = replace(request, limits=replace(request.limits, working_bytes=16 * 1024**2))
    streams: dict[str, Any] = {
        name: np.random.default_rng(i)
        for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
    }
    before = json.dumps([rng.bit_generator.state for rng in streams.values()])
    with pytest.raises(ValueError, match="batch graph|limit|budget"):
        p.sample_batch_graph_pass(request, pipeline_prior=_pipeline(), **streams)
    assert json.dumps([rng.bit_generator.state for rng in streams.values()]) == before


@pytest.mark.parametrize("mode", ["local", "meta", "global"])
def test_batch_graph_respects_shared_sampling_mode_with_alternate_engine(mode: str) -> None:
    request = replace(_request(), mode=mode)
    result = p.sample_batch_graph_pass(
        request,
        pipeline_prior=_pipeline(),
        named_rng=np.random.Generator(np.random.Philox(114)),
        raw_rng=np.random.Generator(np.random.Philox(115)),
        calibration_rng=np.random.Generator(np.random.Philox(116)),
        fit_rng=np.random.Generator(np.random.Philox(117)),
    )
    assert result.request.mode == mode
    result.validate_replay()


def test_nonfinite_capture_cannot_be_retained_as_success(monkeypatch: pytest.MonkeyPatch) -> None:
    original = PipelineEvaluation.finish

    def invalid_capture(self: PipelineEvaluation, value: torch.Tensor):
        state, readout = original(self, value)
        readout[0, 0] = float("nan")
        return state, readout

    monkeypatch.setattr(PipelineEvaluation, "finish", invalid_capture)
    streams: dict[str, Any] = {
        name: np.random.default_rng(i)
        for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
    }
    before = json.dumps([rng.bit_generator.state for rng in streams.values()])
    with pytest.raises(ValueError, match="nonfinite batch graph"):
        p.sample_batch_graph_pass(_request(), pipeline_prior=_pipeline(), **streams)
    assert json.dumps([rng.bit_generator.state for rng in streams.values()]) == before
