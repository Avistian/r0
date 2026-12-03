"""Frozen fitted chains retain source custody and actual support reference streams."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def source_graph():
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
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


def population_source(population: str = "support-only"):
    return p.sample_parameterized_population_graph(
        source_graph(),
        (
            (
                1,
                p.PopulationTreeParameterPrior(
                    base=p.PopulationTreePlan(rows=8 if population == "support-only" else 16),
                    population=population,
                    profile="tabicl-pinned-depth-count-v1",
                ),
            ),
        ),
        population=population,
        seed=37,
        task_id=41,
        parameter_rng=np.random.default_rng(1),
        input_rng=np.random.default_rng(2),
        target_rng=np.random.default_rng(3),
        backend_rng=np.random.default_rng(4),
    )


def append(
    parent: p.FunctionalCausalRecipe | p.InterventionChain,
    request: p.TypedInterventionPolicyRequest,
    basis: str = "current",
):
    return p.sample_intervention_chain(
        parent,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )


def test_frozen_support_chain_uses_current_partition_and_preserves_saved_origin(tmp_path: Path):
    source = population_source()
    request = p.TypedInterventionPolicyRequest(
        source,
        (2,),
        kind="soft",
        eligibility=(0,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=43,
        reference_task_id=47,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(5.0,)),),
    )
    first = append(source, request)
    before = p.generate_task(source, seed=43, task_id=47)
    changed = p.generate_task(first, seed=43, task_id=47)
    torch.testing.assert_close(changed.inputs[:, 0], before.inputs[:, 0] * 5, rtol=0, atol=0)
    hard = replace(
        request,
        kind="hard",
        parameter_laws=(),
        locations=(p.InterventionPolicyLocation(0, channels=(0,)),),
    )
    current = append(first, hard)
    origin = append(first, hard, "origin")
    assert current.steps[-1].policy.bounds[0].minimum == (float(changed.inputs[:, 0].min()),)
    assert current.steps[-1].policy.bounds[0].maximum == (float(changed.inputs[:, 0].max()),)
    assert origin.steps[-1].policy.bounds[0].minimum == (float(before.inputs[:, 0].min()),)
    assert asdict(current.origin) == asdict(source)
    assert isinstance(current.origin, p.SampledPopulationFittedGraph)
    assert current.origin.fit_seed == 37
    assert current.origin.fit_task_id == 41
    assert any("support" in raw.owner for raw in current.steps[-1].policy.reference_raw)
    assert any("query" in raw.owner for raw in current.steps[-1].policy.reference_raw)
    run = g.request_from_dict(
        {
            "recipe": json.loads(json.dumps(asdict(current))),
            "seed": 43,
            "start": 47,
            "count": 1,
            "max_seconds": 30,
            "max_bytes": 8_000_000,
        }
    )
    result = g.run_generation(run, tmp_path)
    assert result.completed == 1, result
    saved = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    restored = p.recipe_from_dict(json.loads(saved.recipe_json)["recipe"])
    assert isinstance(restored, p.InterventionChain)
    assert asdict(restored.origin) == asdict(source)
    replay = p.generate_task(restored, seed=43, task_id=47)
    assert saved.episode_id == replay.episode_id
    assert torch.equal(saved.inputs, replay.inputs)
    assert p.explain_generation(saved, [15, 0])["rows"] == [15, 0]
    raw = json.loads(json.dumps(asdict(current)))
    raw["origin"]["fit_seed"] += 1
    with pytest.raises(ValueError, match="replay|differ|fit|parent|source"):
        p.recipe_from_dict(raw)


def fitted_source(family: str):
    skeleton = source_graph()
    if family in ("population", "sampled-population"):
        sampled = population_source("batch-refit-reference")
        if family == "sampled-population":
            return sampled
        return p.PopulationFittedGraph(
            sampled.task,
            sampled.nodes,
            sampled.observed,
            sampled.target,
            sampled.limits,
            fits=sampled.fits,
            population=sampled.population,
            fit_seed=sampled.fit_seed,
            fit_task_id=sampled.fit_task_id,
        )
    if family in ("xgboost", "sampled-xgboost"):
        xgb = p.sample_parameterized_xgboost_graph(
            skeleton,
            (
                (
                    1,
                    p.XGBoostParameterPrior(
                        p.XGBoostFitPlan(input_width=1, output_width=1, rows=32)
                    ),
                ),
            ),
            parameter_rng=np.random.default_rng(1),
            input_rng=np.random.default_rng(2),
            target_rng=np.random.default_rng(3),
            backend_rng=np.random.default_rng(4),
        )
        return xgb if family == "sampled-xgboost" else p.with_xgboost_fits(skeleton, xgb.fits)
    plan = p.FittedTreePlan(input_width=1, rows=32)
    if family == "sampled-independent":
        return p.sample_parameterized_fitted_graph(
            skeleton,
            ((1, p.FittedTreeParameterPrior(plan)),),
            parameter_rng=np.random.default_rng(0),
            prefix_rng=np.random.default_rng(1),
            input_rng=np.random.default_rng(2),
            target_rng=np.random.default_rng(3),
            backend_rng=np.random.default_rng(4),
        )
    return p.sample_fitted_graph(
        skeleton,
        ((1, plan),),
        prefix_rng=np.random.default_rng(1),
        input_rng=np.random.default_rng(2),
        target_rng=np.random.default_rng(3),
        backend_rng=np.random.default_rng(4),
    )


@pytest.mark.parametrize(
    "family",
    [
        "independent",
        "sampled-independent",
        "population",
        "sampled-population",
        "xgboost",
        "sampled-xgboost",
    ],
)
def test_frozen_fitted_chain_keeps_hard_clamp_through_exported_parameter_edits(
    family: str, monkeypatch: pytest.MonkeyPatch
):
    source = fitted_source(family)
    tree = pytest.importorskip("sklearn.tree")
    import xgboost

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("frozen chain must not fit a new source")

    monkeypatch.setattr(tree.DecisionTreeRegressor, "fit", forbidden)
    monkeypatch.setattr(xgboost, "train", forbidden)
    hard = p.TypedInterventionPolicyRequest(
        source,
        (2,),
        (p.InterventionPolicyLocation(1, channels=(0,)),),
        eligibility=(1,),
        count=1,
        mode="matched",
        reference_rows=16,
        bounds_lifecycle="source-reference-population",
        reference_seed=43,
        reference_task_id=47,
    )
    first = append(source, hard)
    path = ("initial",) if "xgboost" in family else ("outputs", "0", "trees", "0", "values")
    soft = replace(
        hard,
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(1, path, "choice-r0", choices=(9.0,)),),
    )
    current = append(first, soft)
    unmasked = p.generate_task(append(source, soft), seed=43, task_id=47)
    baseline = p.generate_task(source, seed=43, task_id=47)
    assert not torch.equal(unmasked.inputs[:, 1], baseline.inputs[:, 1])
    assert torch.equal(unmasked.inputs[:, 0], baseline.inputs[:, 0])
    first_task = p.generate_task(first, seed=43, task_id=47)
    task = p.generate_task(current, seed=43, task_id=47)
    assert torch.equal(task.inputs, first_task.inputs)
    assert torch.equal(task.targets, first_task.targets)
    assert asdict(current.origin) == asdict(source)
    assert isinstance(
        current.origin,
        (p.FittedFunctionalCausalRecipe, p.PopulationFittedGraph, p.XGBoostFittedGraph),
    )
    assert current.origin.fits == source.fits
    change = current.steps[-1].policy.runtime.interventions[0]
    assert isinstance(change, p.SoftIntervention)
    assert change.function != source.nodes[1].function
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(current))))
    assert restored == current
    assert p.explain_generation(task, [15, 0])["rows"] == [15, 0]


def test_frozen_chain_refuses_invalid_support_metadata_before_restore_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    source = population_source()
    request = p.TypedInterventionPolicyRequest(
        source,
        (2,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        reference_rows=16,
        bounds_lifecycle="source-reference-population",
        reference_seed=43,
        reference_task_id=47,
    )
    chain = append(append(source, request), request)
    raw = json.loads(json.dumps(asdict(chain)))
    raw["steps"][1]["policy"]["request"]["reference_rows"] = 8

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("invalid reference admitted before source snapshot replay")

    with monkeypatch.context() as patch:
        patch.setattr(type(source.parameter_samples[0][1].initial_rng), "restore", forbidden)
        with pytest.raises(ValueError, match="complete source-reference"):
            p.recipe_from_dict(raw)
    streams = tuple(np.random.default_rng(seed) for seed in (11, 13, 17))
    before = [str(rng.bit_generator.state) for rng in streams]
    with pytest.raises(ValueError, match="draw|limit"):
        p.sample_intervention_chain(
            chain,
            replace(request, raw_limits=p.RawDrawLimits(draws=1)),
            selection_rng=streams[0],
            value_rng=streams[1],
            calibration_rng=streams[2],
        )
    assert [str(rng.bit_generator.state) for rng in streams] == before
