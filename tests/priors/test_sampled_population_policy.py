"""Sampled row-owned policies preserve actual forest bounds and source custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def population(family: str = "functional"):
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    base = p.FunctionalCausalRecipe(
        task,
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
    if family == "native":
        base = p.NativeCausalRecipe(
            task, tuple(p.NativeCausalNode(n) for n in base.nodes), ((1, 0),), (2, 0)
        )
    elif family == "vector":
        base = p.NativeVectorRecipe(
            task,
            tuple(p.NativeVectorNode(n, (p.VariableDomain(),)) for n in base.nodes),
            ((1, 0),),
            (2, 0),
        )
    elif family == "converted":
        base = p.ConvertedCausalRecipe(
            task,
            tuple(p.ConvertedCausalNode(n) for n in base.nodes),
            (p.ConvertedReadout(1, channel=0),),
            p.ConvertedReadout(2, channel=0),
        )
    plan = p.RecursiveForestPlan(
        input_width=1,
        intervals=((-1.0, 1.0),),
        leaf_mean=(5.0,),
        leaf_scale=(0.1,),
        source="r0-extension-v1",
        estimators=1,
        min_depth=0,
        max_depth=0,
        lifecycle="fresh-forest-per-row",
        populations=16,
    )
    return p.realize_recursive_population_graph(
        p.RecursivePopulationGraphRequest(base, (p.RecursiveNodePopulationPlan(1, plan),)),
        seed=37,
        task_id=41,
    )


def request(
    source: p.RecursivePopulationGraph | p.CalibratedPopulationGraph | p.CalibratedPopulationQuery,
):
    original = source if isinstance(source, p.RecursivePopulationGraph) else source.original
    location = (
        p.InterventionPolicyLocation(1, kind="native-variable", variable=0, location="native-value")
        if isinstance(original.request.base, (p.NativeCausalRecipe, p.NativeVectorRecipe))
        else p.InterventionPolicyLocation(1, channels=(0,), location="state_and_readout")
    )
    return p.TypedInterventionPolicyRequest(
        original.request.base,
        (2,),
        locations=(location,),
        eligibility=(1,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=original.seed,
        reference_task_id=original.task_id,
    )


def sample(
    source: p.RecursivePopulationGraph | p.CalibratedPopulationGraph | p.CalibratedPopulationQuery,
    policy: p.TypedInterventionPolicyRequest,
):
    return p.sample_population_intervention_policy(
        source,
        policy,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
def test_bounds_use_row_forests_not_authored_placeholders(family: str):
    source = population(family)
    before = p.generate_task(source, seed=37, task_id=41)
    placeholder = p.generate_task(source.request.base, seed=37, task_id=41)
    assert not torch.equal(before.inputs, placeholder.inputs)
    policy = sample(source, request(source))
    assert policy.bounds[0].minimum == (float(before.inputs.min()),)
    assert policy.bounds[0].maximum == (float(before.inputs.max()),)
    assert asdict(policy.runtime.base) == asdict(source)
    assert isinstance(policy.runtime, p.RecursivePopulationGraphIntervention)
    assert policy.runtime.samples == tuple(b.sample for b in source.bindings)
    after = p.generate_task(policy, seed=37, task_id=41)
    assert torch.all(after.inputs == after.inputs[0])
    assert torch.equal(after.targets, after.inputs[:, 0] * 3)


def test_saved_policy_replay_and_bounds_tamper_refusal(tmp_path: Path):
    source = population()
    policy = sample(source, request(source))
    raw = json.loads(json.dumps(asdict(policy)))
    restored = p.recipe_from_dict(raw)
    wanted = p.generate_task(policy, seed=37, task_id=41)
    assert p.generate_task(restored, seed=37, task_id=41).episode_id == wanted.episode_id
    outcome = g.run_generation(
        g.RunRequest(
            policy, seed=37, start=41, count=1, group_size=1, max_seconds=30, max_bytes=8 * 1024**2
        ),
        tmp_path,
    )
    assert outcome.completed == 1
    saved = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    assert saved.recipe_json == wanted.recipe_json
    assert torch.equal(saved.inputs, wanted.inputs)
    raw["bounds"][0]["minimum"][0] -= 1
    with pytest.raises(ValueError, match="source-bound replay"):
        p.recipe_from_dict(raw)


@pytest.mark.parametrize("mode", ["matched", "population"])
@pytest.mark.parametrize("query", [False, True])
def test_calibration_and_query_source_lineage_survive_policy(mode: str, query: bool):
    calibrated = p.calibrate_population_graph(
        population(), calibration_rows=32, calibration_seed=71, calibration_task_id=73
    )
    source = (
        p.realize_calibrated_population_query(calibrated, seed=79, task_id=83)
        if query
        else calibrated
    )
    policy = sample(source, replace(request(source), mode=mode, population=7))
    assert isinstance(policy.runtime, p.CalibratedPopulationIntervention)
    assert asdict(policy.runtime.calibration) == asdict(source.calibration)
    assert asdict(policy.runtime.base) == asdict(source)
    baseline = p.generate_task(source, seed=source.original.seed, task_id=source.original.task_id)
    assert policy.bounds[0].minimum == (float(baseline.inputs.min()),)
    after = p.generate_task(policy, seed=source.original.seed, task_id=source.original.task_id)
    assert torch.equal(after.context_indices, baseline.context_indices)
    assert torch.equal(after.query_indices, baseline.query_indices)
    if mode == "matched":
        assert policy.runtime.original.samples == tuple(b.sample for b in source.original.bindings)
    else:
        assert policy.runtime.original.samples != tuple(b.sample for b in source.original.bindings)


def test_soft_authored_edits_preserve_forests_and_refusals_preserve_rng():
    source = population()
    soft = replace(
        request(source),
        kind="soft",
        locations=(),
        eligibility=(0,),
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    policy = sample(source, soft)
    assert isinstance(policy.runtime, p.RecursivePopulationGraphIntervention)
    assert policy.runtime.samples == tuple(b.sample for b in source.bindings)
    assert policy.bounds == ()
    streams = [np.random.default_rng(i) for i in range(3)]
    states = [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams]
    for invalid in (
        replace(request(source), reference_seed=99),
        replace(request(source), raw_limits=p.RawDrawLimits(draws=1)),
        replace(
            soft,
            eligibility=(1,),
            parameter_laws=(
                p.InterventionParameterLaw(1, ("matrix",), "choice-r0", choices=(2.0,)),
            ),
        ),
    ):
        with pytest.raises(ValueError, match="reference|placeholders|draw|budget"):
            p.sample_population_intervention_policy(
                source,
                invalid,
                selection_rng=streams[0],
                value_rng=streams[1],
                calibration_rng=streams[2],
            )
        assert [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams] == states
