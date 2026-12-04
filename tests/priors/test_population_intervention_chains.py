"""Nested policies must retain actual row-owned forests, clamps and source lineage."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_sampled_population_policy import population, request

from r0.modules import priors as p


def append(
    parent: p.RecursivePopulationGraph
    | p.CalibratedPopulationGraph
    | p.CalibratedPopulationQuery
    | p.PopulationInterventionChain,
    policy: p.TypedInterventionPolicyRequest,
    basis: str = "current",
):
    return p.sample_population_intervention_chain(
        parent,
        policy,
        basis=basis,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )


def test_bound_forest_survives_soft_only_prefix_and_current_clamp():
    source = population()
    hard = request(source)
    soft = replace(
        hard,
        kind="soft",
        locations=(),
        eligibility=(0,),
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    first = append(source, soft)
    baseline = p.generate_task(source, seed=37, task_id=41)
    actual = p.generate_task(first, seed=37, task_id=41)
    assert torch.equal(actual.inputs, baseline.inputs)
    assert not torch.equal(
        actual.inputs, p.generate_task(source.request.base, seed=37, task_id=41).inputs
    )
    second = append(first, hard)
    third = append(second, soft)
    current = append(third, hard)
    original = append(third, hard, "origin")
    clamped = p.generate_task(second, seed=37, task_id=41)
    assert torch.equal(p.generate_task(third, seed=37, task_id=41).inputs, clamped.inputs)
    assert current.steps[-1].policy.bounds[0].minimum == current.steps[-1].policy.bounds[0].maximum
    assert original.steps[-1].policy.bounds[0].minimum == (float(baseline.inputs.min()),)
    assert current.steps[-1].parent_id == third.identity


def test_soft_only_identity_hook_never_disables_a_bound_node_zero():
    template = population()
    source = p.realize_recursive_population_graph(
        replace(
            template.request, replacements=(replace(template.request.replacements[0], node=0),)
        ),
        seed=37,
        task_id=41,
    )
    soft = replace(
        request(source),
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(1, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    chain = append(source, soft)
    actual = p.generate_task(chain, seed=37, task_id=41)
    baseline = p.generate_task(source, seed=37, task_id=41)
    torch.testing.assert_close(actual.inputs, baseline.inputs / 500, rtol=1e-14, atol=1e-14)


def test_fresh_matched_prefix_reuses_current_forest_and_basis():
    source = population()
    hard = request(source)
    soft = replace(
        hard,
        kind="soft",
        locations=(),
        eligibility=(0,),
        mode="population",
        population=7,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    first = append(source, soft)
    second = append(first, replace(soft, mode="matched"))
    assert first.steps[-1].samples == second.steps[-1].samples
    assert first.steps[-1].samples != tuple(b.sample for b in source.bindings)
    actual = p.generate_task(second, seed=37, task_id=41)
    original = p.generate_task(source, seed=37, task_id=41)
    assert not torch.equal(actual.inputs, original.inputs)
    current_bound = append(second, hard)
    origin_bound = append(second, hard, "origin")
    assert current_bound.steps[-1].policy.bounds[0].minimum == (float(actual.inputs.min()),)
    assert origin_bound.steps[-1].policy.bounds[0].minimum == (float(original.inputs.min()),)
    assert append(second, soft).steps[-1].samples == first.steps[-1].samples


def test_calibrated_query_chain_json_saved_replay_and_tamper(tmp_path: Path):
    import json
    from dataclasses import asdict

    from r0.modules import generation as g

    fitted = p.calibrate_population_graph(
        population(), calibration_rows=32, calibration_seed=71, calibration_task_id=73
    )
    source = p.realize_calibrated_population_query(fitted, seed=79, task_id=83)
    first = append(source, replace(request(source), mode="population", population=7))
    chain = append(first, request(source))
    task = p.generate_task(chain, seed=79, task_id=83)
    assert asdict(chain.source) == asdict(source)
    torch.testing.assert_close(
        task.scores, source.calibration.apply(task.inputs * 3), rtol=0, atol=0
    )
    raw = json.loads(json.dumps(asdict(chain)))
    replay = p.generate_task(p.recipe_from_dict(raw), seed=79, task_id=83)
    assert replay.recipe_json == task.recipe_json
    assert torch.equal(replay.targets, task.targets)
    outcome = g.run_generation(
        g.RunRequest(
            chain, seed=79, start=83, count=1, group_size=1, max_seconds=30, max_bytes=8 * 1024**2
        ),
        tmp_path,
    )
    assert outcome.completed == 1
    saved = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    assert saved.recipe_json == task.recipe_json
    import pytest

    raw["steps"][-1]["parent_id"] = "wrong"
    with pytest.raises(ValueError, match="parent-bound replay"):
        p.recipe_from_dict(raw)
    raw = json.loads(json.dumps(asdict(chain)))
    raw["steps"][-1]["samples"][0]["forests"][0]["trees"][0]["nodes"][0]["value"][0] += 1
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(raw)


def test_row_chain_refuses_refits_partial_rows_and_rolls_back_streams():
    from copy import deepcopy

    import pytest

    source = population()
    bad = replace(
        request(source),
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(1, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    streams = tuple(np.random.default_rng(i) for i in range(3))
    before = [deepcopy(s.bit_generator.state) for s in streams]
    with pytest.raises(ValueError, match="forest placeholders"):
        p.sample_population_intervention_chain(
            source, bad, selection_rng=streams[0], value_rng=streams[1], calibration_rng=streams[2]
        )
    assert before == [s.bit_generator.state for s in streams]
    with pytest.raises(ValueError, match="complete original"):
        append(source, replace(request(source), reference_rows=8))


@pytest.mark.parametrize("family", ["native", "vector", "converted"])
def test_typed_row_chain_keeps_real_forest_bounds(family: str):
    source = population(family)
    first = append(source, request(source))
    second = append(first, request(source))
    before = p.generate_task(source, seed=37, task_id=41)
    after = p.generate_task(second, seed=37, task_id=41)
    assert first.steps[-1].policy.bounds[0].minimum == (float(before.inputs.min()),)
    assert second.steps[-1].policy.bounds[0].minimum == second.steps[-1].policy.bounds[0].maximum
    assert torch.all(after.inputs == after.inputs[0])


def test_chain_step_and_metadata_limits_precede_replay():
    from dataclasses import asdict

    source = population()
    chain = append(source, request(source))
    raw = asdict(chain)
    raw["steps"] = raw["steps"] * 17
    with pytest.raises(ValueError, match="step limit"):
        p.recipe_from_dict(raw)
    with pytest.raises(ValueError, match="parameter|storage"):
        p.recipe_from_dict(asdict(chain), limits=replace(p.CausalLimits(), parameters=1))
    with pytest.raises(ValueError, match="exact original row identity"):
        p.generate_task(chain, seed=37, task_id=42)
