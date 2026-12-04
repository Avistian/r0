"""Frozen population fits retain whole fit custody through sampled policies."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def source(mode: str, sampled: bool):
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
    plan = p.PopulationTreePlan(rows=8 if mode == "support-only" else 16, depth=2)
    kwargs: dict[str, Any] = dict(
        population=mode,
        seed=37,
        task_id=41,
        input_rng=np.random.default_rng(2),
        target_rng=np.random.default_rng(3),
        backend_rng=np.random.default_rng(4),
        mixed=p.MixedFitPopulation(categorical_fraction=(0.0, 0.0))
        if mode == "mixed-independent"
        else None,
    )
    if sampled:
        return p.sample_parameterized_population_graph(
            skeleton,
            (
                (
                    1,
                    p.PopulationTreeParameterPrior(
                        base=plan, population=mode, profile="tabicl-pinned-depth-count-v1"
                    ),
                ),
            ),
            parameter_rng=np.random.default_rng(1),
            **kwargs,
        )
    return p.fit_population_graph(skeleton, ((1, plan),), **kwargs)


@pytest.mark.parametrize("mode", ["batch-refit-reference", "mixed-independent"])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("kind", ["hard", "soft"])
def test_frozen_population_policy_preserves_actual_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    sampled: bool,
    kind: str,
) -> None:
    tree = pytest.importorskip("sklearn.tree")
    base = source(mode, sampled)
    before = p.generate_task(base, seed=37, task_id=41)

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("policy must not refit frozen population trees")

    monkeypatch.setattr(tree.DecisionTreeRegressor, "fit", forbidden)
    request = p.TypedInterventionPolicyRequest(
        base,
        (2,),
        (p.InterventionPolicyLocation(1, channels=(0,)),) if kind == "hard" else (),
        kind=kind,
        eligibility=(1,),
        count=1,
        mode="population" if sampled and kind == "soft" else "matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=37,
        reference_task_id=41,
        parameter_laws=()
        if kind == "hard"
        else (
            p.InterventionParameterLaw(
                1, ("outputs", "0", "trees", "0", "values"), "normal-r0", location=2.0, scale=0.1
            ),
        ),
    )
    policy = p.sample_typed_intervention_policy(
        request,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )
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
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    raw = json.loads(saved.after.recipe_json)["recipe"]
    assert p.recipe_from_dict(raw) == policy
    assert p.explain_generation(saved.after, [15, 0])["rows"] == [15, 0]
    if mode == "batch-refit-reference" and sampled and kind == "hard":
        query = p.generate_typed_policy_pair(policy, seed=43, task_id=47)
        query_base = p.generate_task(base, seed=43, task_id=47)
        torch.testing.assert_close(query.before.inputs, query_base.inputs, rtol=0, atol=0)
        assert json.loads(query.after.recipe_json)["recipe"]["request"]["base"] == json.loads(
            json.dumps(asdict(base))
        )
        for retained in (raw["request"]["base"], raw["runtime"]["base"]):
            retained["fits"][0]["realization"]["inputs"][0][0] += 1.0
        with pytest.raises(ValueError, match="replay|custody|differ|mismatch"):
            p.recipe_from_dict(raw)


def test_support_policy_refuses_before_fit_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    accepted = source("batch-refit-reference", False)
    support = source("support-only", True)
    request = p.TypedInterventionPolicyRequest(
        accepted,
        (2,),
        (p.InterventionPolicyLocation(1, channels=(0,)),),
        eligibility=(1,),
        count=1,
        reference_rows=16,
    )
    raw = json.loads(json.dumps(asdict(request)))
    raw["base"] = json.loads(json.dumps(asdict(support)))

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("support source restored before lifecycle refusal")

    monkeypatch.setattr(type(support.fits[0].realization.initial_rng[0]), "restore", forbidden)
    with pytest.raises(ValueError, match="support"):
        p.typed_intervention_policy_request_from_dict(raw)
