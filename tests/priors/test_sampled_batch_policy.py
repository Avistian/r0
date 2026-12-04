"""Automatic batch hard policies use actual retained state/readout bounds."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def batch_source():
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    request = p.JointGraphRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        ((), (0,), (1,)),
        (1, 1, 1),
        ((0, 0), (1, 0)),
        ((2, 0),),
        calibration_rows=16,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        function_prior=functions,
    )
    batch = p.sample_batch_graph_pass(
        request,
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
def test_sampled_batch_saved_reference_bounds(tmp_path: Path, location: str):
    source = batch_source()
    request = p.BatchInterventionPolicyRequest(
        source,
        (
            p.InterventionPolicyLocation(0, channels=(0,), location=location),
            p.InterventionPolicyLocation(1, channels=(0,), location=location),
        ),
        count=1,
    )
    policy = p.sample_batch_intervention_policy(
        request, selection_rng=np.random.default_rng(11), value_rng=np.random.default_rng(13)
    )
    assert len(policy.selected) == 1
    assert asdict(policy.source) == asdict(source)
    for bound in policy.bounds:
        address = request.locations[bound.location]
        stage = "readout" if location == "readout" else "state"
        values = np.asarray(getattr(source.batch.nodes[address.node], stage))[:, address.channels]
        assert bound.reference_stage == stage
        assert bound.minimum == tuple(values.min(0))
        assert bound.maximum == tuple(values.max(0))
    pair = p.generate_sampled_batch_policy_pair(policy, seed=37, task_id=41)
    before = p.generate_task(source, seed=37, task_id=41)
    torch.testing.assert_close(pair.before.inputs, before.inputs, rtol=0, atol=0)
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    assert p.recipe_from_dict(json.loads(saved.after.recipe_json)["recipe"]) == policy


def controls(source: p.BatchGraphRecipe):
    return p.BatchInterventionPolicyRequest(
        source,
        (
            p.InterventionPolicyLocation(0, channels=(0,), location="state"),
            p.InterventionPolicyLocation(1, channels=(0,), location="readout"),
        ),
        count=1,
    )


def draw(request: p.BatchInterventionPolicyRequest):
    return p.sample_batch_intervention_policy(
        request, selection_rng=np.random.default_rng(11), value_rng=np.random.default_rng(13)
    )


def test_sampled_batch_metadata_refuses_before_source_restore(monkeypatch: pytest.MonkeyPatch):
    from typing import Any

    source = batch_source()
    policy = draw(controls(source))
    raw = json.loads(json.dumps(asdict(policy)))

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("source RNG restored before policy metadata refusal")

    monkeypatch.setattr(type(source.batch.initial[0]), "restore", forbidden)
    invalid = json.loads(json.dumps(raw))
    invalid["selected"] = [0, 0]
    with pytest.raises(ValueError, match="selected"):
        p.recipe_from_dict(invalid)
    invalid = json.loads(json.dumps(raw))
    invalid["bounds"][0]["reference_stage"] = "invented"
    with pytest.raises(ValueError, match="bound"):
        p.recipe_from_dict(invalid)
    invalid = json.loads(json.dumps(raw))
    invalid["request"]["raw_limits"]["state_bytes"] = 100_000_000
    with pytest.raises(ValueError, match="budget"):
        p.recipe_from_dict(invalid)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(policy, seed=99, task_id=41)


def test_sampled_batch_rng_reproducibility_and_failure_preserves_callers():
    from dataclasses import replace

    source = batch_source()
    request = controls(source)
    assert draw(request) == draw(request)
    streams = [np.random.default_rng(i) for i in (11, 13)]
    states = [str(r.bit_generator.state) for r in streams]
    tiny = replace(request, raw_limits=p.RawDrawLimits(state_bytes=32))
    with pytest.raises(ValueError, match="byte|snapshot|state"):
        p.sample_batch_intervention_policy(tiny, selection_rng=streams[0], value_rng=streams[1])
    assert [str(r.bit_generator.state) for r in streams] == states
    with pytest.raises(ValueError, match="distinct"):
        p.sample_batch_intervention_policy(request, selection_rng=streams[0], value_rng=streams[0])
    assert [str(r.bit_generator.state) for r in streams] == states


def test_sampled_batch_source_custody_and_saved_run(tmp_path: Path):
    policy = draw(controls(batch_source()))
    raw = json.loads(json.dumps(asdict(policy)))
    invalid_bounds = json.loads(json.dumps(raw))
    invalid_bounds["bounds"][0]["minimum"][0] -= 0.1
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(invalid_bounds)
    raw["request"]["source"]["batch"]["nodes"][0]["readout"][0][0] += 1
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(raw)
    request = g.RunRequest(
        policy, seed=37, start=41, count=1, max_seconds=20, max_bytes=8 * 1024**2
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    assert g.run_generation(request, tmp_path).attempted == 0
    trace = p.explain_generation(p.generate_task(policy, seed=37, task_id=41), [15, 0])
    assert trace["kind"] == "sampled_batch_policy"
    assert trace["selected"] == list(policy.selected)


def test_sampled_batch_typed_native_saved_pair(tmp_path: Path):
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
                modes=("softmax_disc",), function=functions, embeddings=roots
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
    source = p.TypedBatchGraphRecipe(batch, 37, 41)
    targets = {a[0] for a in batch.plan.layout.spans[1]}
    node = next(i for i in range(len(batch.nodes)) if i not in targets)
    request = p.BatchInterventionPolicyRequest(
        source, (p.InterventionPolicyLocation(node, channels=(0,), location="state"),), count=1
    )
    policy = draw(request)
    pair = p.generate_sampled_batch_policy_pair(policy, seed=37, task_id=41)
    assert pair.after.target_origin == "native-variable-v1"
    assert asdict(policy.source) == asdict(source)
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    assert json.loads(saved.card_json)["bounds"] == json.loads(pair.card_json)["bounds"]


def test_sampled_batch_run_identity_refuses_before_restore(monkeypatch: pytest.MonkeyPatch):
    from typing import Any

    policy = draw(controls(batch_source()))
    request = g.RunRequest(
        policy, seed=37, start=41, count=1, max_seconds=20, max_bytes=8 * 1024**2
    )

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("run header restored original source before identity refusal")

    monkeypatch.setattr(type(policy.source.batch.initial[0]), "restore", forbidden)
    for key, value in (("seed", 99), ("count", 2)):
        raw = json.loads(json.dumps(asdict(request)))
        raw[key] = value
        with pytest.raises(ValueError, match="identity|count"):
            g.request_from_dict(raw)


def test_batch_fraction_policy_keeps_original_bounds_and_constant_outcomes():
    from dataclasses import replace

    source = batch_source()
    request = replace(controls(source), count=None, fraction=0.6)
    policy = draw(request)
    assert set(policy.selected) == {0, 1}
    assert len(policy.bounds) == 2
    for bound in policy.bounds:
        address = request.locations[bound.location]
        reference = np.asarray(getattr(source.batch.nodes[address.node], bound.reference_stage))
        assert bound.minimum == (float(reference[:, 0].min()),)
        assert bound.maximum == (float(reference[:, 0].max()),)
    after = p.generate_task(policy, seed=37, task_id=41)
    assert torch.all(after.inputs[:, 1] == after.inputs[0, 1])
    assert asdict(policy.source) == asdict(source)
