"""Whole-source policies preserve actual-parent XGBoost fit and sampled custody."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def population_source(family: str, population: str):
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    base = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1000.0,),))),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        ),
        ((0, 0), (1, 0)),
        ((2, 0),),
    )
    if family == "native":
        base = p.NativeCausalRecipe(
            task, tuple(p.NativeCausalNode(n) for n in base.nodes), ((0, 0), (1, 0)), (2, 0)
        )
    elif family == "vector":
        base = p.NativeVectorRecipe(
            task,
            tuple(p.NativeVectorNode(n, (p.VariableDomain(),)) for n in base.nodes),
            ((0, 0), (1, 0)),
            (2, 0),
        )
    elif family == "converted":
        base = p.ConvertedCausalRecipe(
            task,
            tuple(p.ConvertedCausalNode(n) for n in base.nodes),
            (p.ConvertedReadout(0, channel=0), p.ConvertedReadout(1, channel=0)),
            p.ConvertedReadout(2, channel=0),
        )
    plan = p.PopulationXGBoostPlan(
        rows=8 if population == "support-only" else 16, input_width=1, output_width=1
    )
    prior = p.XGBoostParameterPrior(plan, version="population-xgboost-parameter-prior-v1")
    return p.sample_parameterized_xgboost_population_graph(
        base,
        ((1, prior),),
        population=population,
        seed=37,
        task_id=41,
        parameter_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "independent-ancestors"]
)
def test_population_xgboost_policy_saved_whole_source(
    tmp_path: Path,
    family: str,
    population: str,
) -> None:
    source = population_source(family, population)
    seed = 43 if population == "independent-ancestors" else 37
    before = p.generate_task(source, seed=seed, task_id=41)
    location = (
        p.InterventionPolicyLocation(1, kind="native-variable", variable=0, location="native-value")
        if family in ("native", "vector")
        else p.InterventionPolicyLocation(1, channels=(0,))
    )
    request = p.TypedInterventionPolicyRequest(
        source.runtime,
        (2,),
        (location,),
        eligibility=(1,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=seed,
        reference_task_id=41,
    )
    policy = p.sample_population_xgboost_policy(
        source,
        request,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )
    assert asdict(policy.source) == asdict(source)
    authored = p.generate_task(source.base, seed=seed, task_id=41)
    assert not torch.equal(authored.inputs[:, 1], before.inputs[:, 1])
    assert policy.policy.bounds[0].minimum == (float(before.inputs[:, 1].min()),)
    assert policy.policy.bounds[0].maximum == (float(before.inputs[:, 1].max()),)
    pair = p.generate_population_xgboost_policy_pair(policy, seed=seed, task_id=41)
    torch.testing.assert_close(pair.before.inputs, before.inputs, rtol=0, atol=0)
    assert pair.before.episode_id == before.episode_id
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    raw = json.loads(saved.after.recipe_json)["recipe"]
    assert p.recipe_from_dict(raw) == policy
    trace = p.explain_generation(saved.after, [15, 0])
    assert trace["kind"] == "sampled_population_xgboost_policy"
    assert trace["rows"] == [15, 0]
    assert trace["query_refit"] is False
    fitting = [
        n for n in trace["nodes"] if n.get("parameters", {}).get("scope") == "fit-population"
    ]
    assert len(fitting) == 2
    assert all(n["parameters"]["fit_seed"] == 37 for n in fitting)


def policy_request(source: p.XGBoostPopulationGraph, **changes: Any):
    fields: dict[str, Any] = dict(
        base=source.runtime,
        label_nodes=(2,),
        locations=(p.InterventionPolicyLocation(1, channels=(0,)),),
        eligibility=(1,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=43 if source.population == "independent-ancestors" else 37,
        reference_task_id=41,
    )
    fields.update(changes)
    return p.TypedInterventionPolicyRequest(**fields)


def sample_policy(source: p.XGBoostPopulationGraph, request: p.TypedInterventionPolicyRequest):
    return p.sample_population_xgboost_policy(
        source,
        request,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )


@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "independent-ancestors"]
)
def test_population_xgboost_soft_edits_never_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, population: str
):
    import xgboost

    source = population_source("functional", population)
    retained = asdict(source)

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("frozen policy must not refit")

    monkeypatch.setattr(xgboost, "train", forbidden)
    policy = sample_policy(
        source,
        policy_request(
            source,
            kind="soft",
            locations=(),
            mode="population",
            parameter_laws=(
                p.InterventionParameterLaw(1, ("initial",), "normal-r0", location=2.0, scale=0.1),
            ),
        ),
    )
    assert asdict(policy.source) == retained
    change = policy.policy.runtime.interventions[0]
    assert isinstance(change, p.SoftIntervention)
    runtime = source.runtime
    assert isinstance(runtime, p.FunctionalCausalRecipe)
    assert change.function != runtime.nodes[1].function
    seed = 43 if population == "independent-ancestors" else 37
    pair = p.generate_population_xgboost_policy_pair(policy, seed=seed, task_id=41)
    assert not torch.equal(pair.before.inputs[:, 1], pair.after.inputs[:, 1])
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    assert p.recipe_from_dict(json.loads(saved.after.recipe_json)["recipe"]) == policy
    assert json.loads(saved.card_json)["query_refit"] is False


def test_population_xgboost_policy_rejects_before_restore(monkeypatch: pytest.MonkeyPatch):
    from dataclasses import replace

    source = population_source("functional", "support-only")
    request = policy_request(source)
    policy = sample_policy(source, request)
    raw = json.loads(json.dumps(asdict(policy)))
    streams = [np.random.default_rng(i) for i in (11, 13, 17)]
    states = [str(r.bit_generator.state) for r in streams]

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("source RNG restored before metadata refusal")

    monkeypatch.setattr(type(source.parameter_samples[0][1].initial_rng), "restore", forbidden)
    for invalid in (
        replace(request, base=source.base),
        replace(request, reference_seed=999),
    ):
        with pytest.raises(ValueError, match="runtime|reference|identity|episode"):
            p.sample_population_xgboost_policy(
                source,
                invalid,
                selection_rng=streams[0],
                value_rng=streams[1],
                calibration_rng=streams[2],
            )
        assert [str(r.bit_generator.state) for r in streams] == states
    oversized = replace(request, raw_limits=p.RawDrawLimits(state_bytes=100_000_000))
    with pytest.raises(ValueError, match="budget|reserve|limit"):
        sample_policy(source, oversized)
    with pytest.raises(ValueError, match="runtime|reference|identity|episode"):
        p.generate_task(policy, seed=999, task_id=41)
    short = json.loads(json.dumps(raw))
    short["policy"]["request"]["reference_rows"] = 8
    with pytest.raises(ValueError, match="reference"):
        p.recipe_from_dict(short)
    raw["policy"]["request"]["base"]["nodes"][1]["function"]["initial"][0] += 1
    with pytest.raises(ValueError, match="exact fitted runtime"):
        p.recipe_from_dict(raw)


def test_population_xgboost_policy_custody_and_rng_rollback():
    from dataclasses import replace

    source = population_source("functional", "independent-ancestors")
    request = policy_request(source)
    policy = sample_policy(source, request)
    raw = json.loads(json.dumps(asdict(policy)))
    raw["source"]["parameter_samples"][0][1]["raw"][0]["values"][0] += 1
    with pytest.raises(ValueError, match="replay|custody|differs"):
        p.recipe_from_dict(raw)
    streams = [np.random.default_rng(i) for i in (11, 13, 17)]
    states = [str(r.bit_generator.state) for r in streams]
    with pytest.raises(ValueError, match="draw|limit"):
        p.sample_population_xgboost_policy(
            source,
            replace(request, raw_limits=p.RawDrawLimits(draws=1)),
            selection_rng=streams[0],
            value_rng=streams[1],
            calibration_rng=streams[2],
        )
    assert [str(r.bit_generator.state) for r in streams] == states
    with pytest.raises(ValueError, match="runtime|reference|identity|episode"):
        p.generate_task(policy, seed=source.fit_seed, task_id=source.fit_task_id)


def test_population_xgboost_policy_saved_run_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = population_source("functional", "support-only")
    policy = sample_policy(source, policy_request(source))
    request = g.RunRequest(
        policy, seed=37, start=41, count=1, max_seconds=20, max_bytes=8 * 1024**2
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    assert g.run_generation(request, tmp_path).attempted == 0

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("run header restored source before refusal")

    monkeypatch.setattr(type(source.parameter_samples[0][1].initial_rng), "restore", forbidden)
    for key, value in (("seed", 99), ("count", 2)):
        raw = json.loads(json.dumps(asdict(request)))
        raw[key] = value
        with pytest.raises(ValueError, match="identity|episode|count"):
            g.request_from_dict(raw)


def test_explicit_population_xgboost_policy_preserves_original_source():
    from dataclasses import fields

    sampled = population_source("functional", "batch-refit-reference")
    source = p.XGBoostPopulationGraph(
        **{
            field.name: getattr(sampled, field.name)
            for field in fields(p.XGBoostPopulationGraph)
            if field.name != "version"
        }
    )
    policy = sample_policy(source, policy_request(source))
    assert p.recipe_from_dict(asdict(policy)) == policy
    assert asdict(policy.source) == asdict(source)
    pair = p.generate_population_xgboost_policy_pair(policy, seed=37, task_id=41)
    assert json.loads(pair.card_json)["query_refit"] is False
