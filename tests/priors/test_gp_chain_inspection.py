"""GP chain traces must use retained roots and cumulative surgery in every scope."""

from dataclasses import replace

import numpy as np
import pytest
from gp_root_fixture import gp_root_recipe

from r0.modules import priors as p


def test_gp_chain_trace_retains_real_roots_clamps_and_parent():
    source = gp_root_recipe("functional")
    request = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0, 1)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=47,
        reference_task_id=59,
    )
    first = p.sample_gp_intervention_chain(
        source,
        request,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )
    soft = replace(
        request,
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(8.0,)),),
    )
    chain = p.sample_gp_intervention_chain(
        first,
        soft,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )
    task = p.generate_task(chain, seed=47, task_id=59)
    result = p.explain_generation(task, [9, 2, 9])
    assert result["kind"] == "gp_intervention_chain"
    nodes = {n["id"]: n for n in result["nodes"]}
    np.testing.assert_array_equal(
        nodes["origin:inputs"]["values"], np.asarray(source.source.draw.values)[[9, 2, 9]]
    )
    np.testing.assert_array_equal(nodes["current:inputs"]["values"], task.inputs[[9, 2, 9]])
    assert nodes["parent:inputs"]["values"] == nodes["current:inputs"]["values"]
    assert result["chain"]["parent_id"] == first.identity
    seen: set[str] = set()
    for node in result["nodes"]:
        assert all(parent in seen for parent in node["parents"])
        seen.add(node["id"])
    with pytest.raises(ValueError, match="replay"):
        p.explain_generation(replace(task, targets=task.targets + 1), [0])


def test_gp_chain_query_trace_retains_fixed_fit_and_fresh_population():
    from test_gp_intervention_chains import append, controls

    original = gp_root_recipe("functional")
    fitted = p.calibrate_gp_root_dag(
        original, calibration_rows=32, calibration_seed=61, calibration_task_id=67
    )
    query = p.realize_gp_root_calibration_query(fitted, seed=71, task_id=73)
    request = replace(
        controls(query.original),
        reference_seed=71,
        reference_task_id=73,
        kind="soft",
        locations=(),
        mode="population",
        population=11,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    first = append(query, request)
    chain = append(first, replace(request, mode="matched"))
    task = p.generate_task(chain, seed=71, task_id=73)
    graph = p.explain_generation(task, [9, 2, 9])
    nodes = {n["id"]: n for n in graph["nodes"]}
    np.testing.assert_array_equal(nodes["current:inputs"]["values"], task.inputs[[9, 2, 9]])
    np.testing.assert_array_equal(
        nodes["current:targets"]["values"], task.targets[[9, 2, 9]].reshape(-1, 1)
    )
    origin = p.generate_task(query, seed=71, task_id=73)
    np.testing.assert_array_equal(
        nodes["origin:target"]["values"], origin.targets[[9, 2, 9]].reshape(-1, 1)
    )
    assert graph["chain"]["origin_population_id"] == query.original.source.population_id
    assert graph["chain"]["current_population_id"] == first.steps[-1].population.population_id
    assert graph["chain"]["parent_population_id"] == graph["chain"]["current_population_id"]


@pytest.mark.parametrize("kind", ["native", "native-vector", "converted"])
def test_gp_chain_typed_source_trace_keeps_original_values(kind: str):
    from test_gp_intervention_chains import append, controls

    source = gp_root_recipe(kind)
    chain = append(source, controls(source))
    task = p.generate_task(chain, seed=47, task_id=59)
    graph = p.explain_generation(task, [2, 0, 2])
    nodes = {n["id"]: n for n in graph["nodes"]}
    np.testing.assert_array_equal(nodes["current:inputs"]["values"], task.inputs[[2, 0, 2]])
    assert graph["chain"]["origin_episode_id"] == graph["chain"]["parent_episode_id"]
