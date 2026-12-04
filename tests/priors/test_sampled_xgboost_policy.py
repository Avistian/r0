"""Frozen sampled XGBoost policies retain original fits and parameter custody."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def fitted() -> p.SampledXGBoostGraph:
    skeleton = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1000.0,),))),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        ),
        ((1, 0),),
        ((2, 0),),
    )
    return p.sample_parameterized_xgboost_graph(
        skeleton,
        ((1, p.XGBoostParameterPrior(p.XGBoostFitPlan(input_width=1, output_width=1, rows=32))),),
        parameter_rng=np.random.default_rng(1),
        input_rng=np.random.default_rng(2),
        target_rng=np.random.default_rng(3),
        backend_rng=np.random.default_rng(4),
    )


@pytest.mark.parametrize("kind", ["hard", "soft"])
def test_sampled_xgboost_policy_retains_fit_and_parameter_custody(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    import xgboost

    base = fitted()
    before = p.generate_task(base, seed=37, task_id=41)

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("policy must not train a new fitted source")

    monkeypatch.setattr(xgboost, "train", forbidden)
    request = p.TypedInterventionPolicyRequest(
        base,
        (2,),
        (p.InterventionPolicyLocation(1, channels=(0,)),) if kind == "hard" else (),
        kind=kind,
        eligibility=(1,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=37,
        reference_task_id=41,
        parameter_laws=()
        if kind == "hard"
        else (p.InterventionParameterLaw(1, ("initial",), "normal-r0", location=2.0, scale=0.1),),
    )
    policy = p.sample_typed_intervention_policy(
        request,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )
    assert isinstance(policy.request.base, p.SampledXGBoostGraph)
    assert asdict(policy.request.base) == asdict(base)
    assert asdict(policy.runtime.base) == asdict(base)
    pair = p.generate_typed_policy_pair(policy, seed=37, task_id=41)
    torch.testing.assert_close(pair.before.inputs, before.inputs, rtol=0, atol=0)
    if kind == "hard":
        assert policy.bounds[0].minimum == (float(before.inputs.min()),)
        assert policy.bounds[0].maximum == (float(before.inputs.max()),)
    else:
        change = policy.runtime.interventions[0]
        assert isinstance(change, p.SoftIntervention)
        assert change.function != base.nodes[1].function
        assert policy.request.base.fits == base.fits
        assert policy.request.base.parameter_samples == base.parameter_samples
    path = tmp_path / "pair"
    g.save_causal_pair(path, pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(path)
    raw = json.loads(saved.after.recipe_json)["recipe"]
    restored = p.recipe_from_dict(raw)
    assert restored == policy
    assert p.explain_generation(saved.after, [15, 0])["rows"] == [15, 0]
    for retained in (raw["request"]["base"], raw["runtime"]["base"]):
        retained["parameter_samples"][0][1]["raw"][0]["values"][0] += 1
    with pytest.raises(ValueError, match="replay|custody|differs"):
        p.recipe_from_dict(raw)


def test_invalid_sampled_fit_policy_refuses_before_source_rng_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = fitted()
    request = p.TypedInterventionPolicyRequest(
        base,
        (2,),
        (p.InterventionPolicyLocation(1, channels=(0,)),),
        eligibility=(1,),
        count=1,
        reference_rows=16,
    )
    raw = json.loads(json.dumps(asdict(request)))
    raw["label_nodes"] = [1]

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("source RNG restored before rejecting invalid policy metadata")

    monkeypatch.setattr(type(base.parameter_samples[0][1].initial_rng), "restore", forbidden)
    with pytest.raises(ValueError, match="label|eligible|selection"):
        p.typed_intervention_policy_request_from_dict(raw)


def test_sampled_fit_policy_raw_limit_failure_preserves_caller_streams() -> None:
    base = fitted()
    request = p.TypedInterventionPolicyRequest(
        base,
        (2,),
        (p.InterventionPolicyLocation(1, channels=(0,)),),
        eligibility=(1,),
        count=1,
        reference_rows=16,
        raw_limits=p.RawDrawLimits(draws=1),
    )
    streams = [np.random.default_rng(seed) for seed in (11, 13, 17)]
    before = [str(stream.bit_generator.state) for stream in streams]
    with pytest.raises(ValueError, match="draw|limit"):
        p.sample_typed_intervention_policy(
            request,
            selection_rng=streams[0],
            value_rng=streams[1],
            calibration_rng=streams[2],
        )
    assert [str(stream.bit_generator.state) for stream in streams] == before
