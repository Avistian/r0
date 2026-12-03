"""Whole fitted-source chains preserve clamps, reference basis and replay custody."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_population_xgboost_policy import policy_request, population_source

from r0.modules import priors as p


def append(
    source: p.XGBoostPopulationGraph | p.PopulationXGBoostInterventionChain,
    request: p.TypedInterventionPolicyRequest,
    basis: str = "current",
):
    return p.sample_population_xgboost_policy(
        source,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )


def test_fitted_chain_hard_soft_current_retains_clamp_and_original_bounds():
    source = population_source("functional", "support-only")
    request = policy_request(source)
    original = p.generate_task(source, seed=37, task_id=41)
    first = append(source, request)
    hard = p.generate_task(first, seed=37, task_id=41)
    soft = append(
        first,
        replace(
            request,
            kind="soft",
            locations=(),
            parameter_laws=(
                p.InterventionParameterLaw(1, ("initial",), "normal-r0", location=2.0, scale=0.1),
            ),
        ),
    )
    after = p.generate_task(soft, seed=37, task_id=41)
    torch.testing.assert_close(after.inputs, hard.inputs, rtol=0, atol=0)
    current = append(soft, request)
    origin = append(soft, request, "origin")
    assert current.steps[-1].policy.bounds[0].minimum == (float(hard.inputs[:, 1].min()),)
    assert current.steps[-1].policy.bounds[0].maximum == (float(hard.inputs[:, 1].max()),)
    assert origin.steps[-1].policy.bounds[0].minimum == (float(original.inputs[:, 1].min()),)
    assert origin.steps[-1].policy.bounds[0].maximum == (float(original.inputs[:, 1].max()),)
    assert asdict(current.source) == asdict(source)
    assert current.steps[-1].parent_id == soft.identity
    assert p.recipe_from_dict(asdict(current)) == current


def test_fitted_chain_saved_request_trace_and_tamper(tmp_path: Path):
    import json

    from r0.modules import generation as g

    source = population_source("functional", "independent-ancestors")
    chain = append(source, policy_request(source))
    chain = append(chain, policy_request(source))
    task = p.generate_task(chain, seed=43, task_id=41)
    trace = p.explain_generation(task, [15, 0])
    assert trace["kind"] == "population_xgboost_intervention_chain"
    assert trace["chain"]["chain_id"] == chain.identity
    assert trace["chain"]["parent_id"] == chain.steps[-1].parent_id
    assert trace["rows"] == [15, 0]
    assert trace["query_refit"] is False
    assert any(n.get("parameters", {}).get("scope") == "fit-population" for n in trace["nodes"])
    request = g.RunRequest(chain, seed=43, start=41, count=1, max_seconds=30, max_bytes=8 * 1024**2)
    assert g.request_from_dict(asdict(request)).recipe == chain
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    assert g.run_generation(request, tmp_path).attempted == 0
    raw = json.loads(json.dumps(asdict(chain)))
    raw["steps"][-1]["parent_id"] = "wrong"
    with pytest.raises(ValueError, match="replay|parent"):
        p.recipe_from_dict(raw)
    raw = json.loads(json.dumps(asdict(chain)))
    raw["source"]["parameter_samples"][0][1]["raw"][0]["values"][0] += 1
    with pytest.raises(ValueError, match="replay|custody|differs"):
        p.recipe_from_dict(raw)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(chain, seed=37, task_id=41)
    bad = asdict(request)
    bad["seed"] = 37
    with pytest.raises(ValueError, match="identity"):
        g.request_from_dict(bad)


def test_fitted_chain_failure_keeps_streams_and_refuses_wrong_reference():

    source = population_source("functional", "support-only")
    chain = append(source, policy_request(source))
    streams = [np.random.default_rng(i) for i in (21, 22, 23)]
    states = [str(r.bit_generator.state) for r in streams]
    for request in (
        replace(policy_request(source), reference_seed=999),
        replace(policy_request(source), raw_limits=p.RawDrawLimits(draws=1)),
    ):
        with pytest.raises(ValueError, match="episode|draw|limit"):
            p.sample_population_xgboost_policy(
                chain,
                request,
                basis="current",
                selection_rng=streams[0],
                value_rng=streams[1],
                calibration_rng=streams[2],
            )
        assert [str(r.bit_generator.state) for r in streams] == states


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "independent-ancestors"]
)
def test_fitted_chain_preserves_all_source_families(family: str, population: str):
    source = population_source(family, population)
    location = (
        p.InterventionPolicyLocation(1, kind="native-variable", variable=0, location="native-value")
        if family in ("native", "vector")
        else p.InterventionPolicyLocation(1, channels=(0,))
    )
    request = policy_request(source, locations=(location,))
    first = append(source, request)
    second = append(first, request)
    seed = 43 if population == "independent-ancestors" else 37
    task = p.generate_task(second, seed=seed, task_id=41)
    decoded = p.recipe_from_dict(asdict(second))
    replay = p.generate_task(decoded, seed=seed, task_id=41)
    assert decoded == second
    assert asdict(second.source) == asdict(source)
    assert task.episode_id == replay.episode_id
    torch.testing.assert_close(task.inputs, replay.inputs, rtol=0, atol=0)
    torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)


def test_fitted_chain_fresh_execution_uses_actual_current_reference():
    source = population_source("functional", "independent-ancestors")
    request = policy_request(source)
    fresh = append(
        source,
        replace(
            request,
            kind="soft",
            locations=(),
            mode="population",
            population=7,
            parameter_laws=(
                p.InterventionParameterLaw(1, ("initial",), "normal-r0", location=2.0, scale=0.1),
            ),
        ),
    )
    original = p.generate_task(source, seed=43, task_id=41)
    current = p.generate_task(fresh, seed=43, task_id=41)
    assert not torch.equal(current.inputs[:, 0], original.inputs[:, 0])
    for basis, expected in (("origin", original), ("current", current)):
        chain = append(fresh, request, basis)
        bounds = chain.steps[-1].policy.bounds[0]
        assert bounds.minimum == (float(expected.inputs[:, 1].min()),)
        assert bounds.maximum == (float(expected.inputs[:, 1].max()),)
        assert asdict(chain.source) == asdict(source)


def test_fitted_chain_identity_refused_before_any_source_restore(monkeypatch: pytest.MonkeyPatch):
    source = population_source("functional", "support-only")
    chain = append(source, policy_request(source))

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("source restored before invalid identity refusal")

    monkeypatch.setattr(type(source.parameter_samples[0][1].initial_rng), "restore", forbidden)
    with pytest.raises(ValueError, match="episode"):
        append(chain, replace(policy_request(source), reference_seed=999))
    with pytest.raises(ValueError, match="episode"):
        p.generate_task(chain, seed=999, task_id=41)
