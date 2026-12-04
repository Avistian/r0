"""Nested row population traces must retain forest paths and actual parent scopes."""

from dataclasses import replace

import numpy as np
import torch
from test_population_intervention_chains import append
from test_sampled_population_policy import population, request

from r0.modules import priors as p


def test_chain_trace_uses_actual_forest_rows_and_clamp_stages():
    source = population()
    first = append(source, request(source))
    soft = replace(
        request(source),
        kind="soft",
        locations=(),
        eligibility=(0,),
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    chain = append(first, soft)
    task = p.generate_task(chain, seed=37, task_id=41)
    graph = p.explain_generation(task, [9, 2, 9])
    assert graph["kind"] == "row_population_intervention_chain"
    nodes = {n["id"]: n for n in graph["nodes"]}
    np.testing.assert_array_equal(nodes["current:inputs"]["values"], task.inputs[[9, 2, 9]])
    assert nodes["parent:inputs"]["values"] == nodes["current:inputs"]["values"]
    assert "origin:population-1-tree-0" in nodes
    assert graph["chain"]["parent_id"] == first.identity
    seen: set[str] = set()
    for node in graph["nodes"]:
        assert all(parent in seen for parent in node["parents"])
        seen.add(node["id"])
    assert torch.all(task.inputs == task.inputs[0])


def test_fresh_calibrated_query_trace_keeps_paths_and_fixed_targets():
    source = p.realize_calibrated_population_query(
        p.calibrate_population_graph(
            population(), calibration_rows=32, calibration_seed=71, calibration_task_id=73
        ),
        seed=79,
        task_id=83,
    )
    soft = replace(
        request(source),
        kind="soft",
        locations=(),
        eligibility=(0,),
        mode="population",
        population=7,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    first = append(source, soft)
    chain = append(first, replace(soft, mode="matched"))
    task = p.generate_task(chain, seed=79, task_id=83)
    graph = p.explain_generation(task, [9, 2, 9])
    nodes = {n["id"]: n for n in graph["nodes"]}
    np.testing.assert_array_equal(nodes["current:inputs"]["values"], task.inputs[[9, 2, 9]])
    np.testing.assert_array_equal(nodes["current:target"]["values"], task.targets[[9, 2, 9], None])
    assert "current:structural-population-1-tree-0" in nodes
    assert "parent:structural-population-1-tree-0" in nodes
    assert nodes["current:fit-statistics"]["values"] == [
        list(source.calibration.center),
        list(source.calibration.scale),
    ]
    seen: set[str] = set()
    for node in graph["nodes"]:
        assert all(parent in seen for parent in node["parents"])
        seen.add(node["id"])


def test_trace_rejects_modified_task_values():
    import pytest

    source = population()
    chain = append(source, request(source))
    task = p.generate_task(chain, seed=37, task_id=41)
    with pytest.raises(ValueError, match="replay|retained"):
        p.explain_generation(replace(task, inputs=task.inputs + 1), [0])


def test_typed_row_chain_traces_preserve_parent_order():
    for family in ("native", "vector", "converted"):
        source = population(family)
        chain = append(source, request(source))
        task = p.generate_task(chain, seed=37, task_id=41)
        graph = p.explain_generation(task, [2, 0, 2])
        nodes = {n["id"]: n for n in graph["nodes"]}
        np.testing.assert_array_equal(nodes["current:inputs"]["values"], task.inputs[[2, 0, 2]])
        seen: set[str] = set()
        for node in graph["nodes"]:
            assert all(parent in seen for parent in node["parents"])
            seen.add(node["id"])
