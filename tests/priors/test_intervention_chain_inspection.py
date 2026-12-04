"""Public chain traces describe cumulative surgery, not just the final equations."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from r0.modules import priors as p


def chain():
    base = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, active_features=1, signal_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0),),
        ((1, 0),),
    )
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )

    def append(
        parent: p.FunctionalCausalRecipe | p.InterventionChain,
        request: p.TypedInterventionPolicyRequest,
    ):
        return p.sample_intervention_chain(
            parent,
            request,
            basis="current",
            selection_rng=np.random.default_rng(3),
            value_rng=np.random.default_rng(5),
            calibration_rng=np.random.default_rng(7),
        )

    first = append(base, request)
    second = append(
        first,
        replace(
            request,
            kind="soft",
            locations=(),
            parameter_laws=(
                p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(8.0,)),
            ),
        ),
    )
    return base, first, second


def test_chain_trace_preserves_prior_clamp_and_original_rows():
    base, first, second = chain()
    task = p.generate_task(second, seed=13, task_id=17)
    rows = [9, 2, 9]
    result = p.explain_generation(task, rows)
    assert result["kind"] == "intervention_chain"
    nodes = {node["id"]: node for node in result["nodes"]}
    for scope, recipe in (("origin", base), ("parent", first), ("current", second)):
        expected = p.generate_task(recipe, seed=13, task_id=17)
        assert torch.equal(
            torch.tensor(nodes[f"{scope}:inputs"]["values"], dtype=expected.inputs.dtype),
            expected.inputs[rows],
        )
        target = nodes.get(f"{scope}:targets", nodes.get(f"{scope}:target"))
        assert target is not None
        assert torch.equal(
            torch.tensor(target["values"], dtype=expected.targets.dtype),
            expected.targets[rows, None],
        )
    assert nodes["parent:inputs"]["values"] == nodes["current:inputs"]["values"]
    assert nodes["origin:inputs"]["values"] != nodes["current:inputs"]["values"]
    assert result["chain"]["parent_id"] == first.identity
    for node in nodes.values():
        assert all(parent in nodes for parent in node["parents"])


def test_chain_trace_rejects_mutated_values_and_observation_metadata():
    _, _, recipe = chain()
    task = p.generate_task(recipe, seed=13, task_id=17)
    with pytest.raises(ValueError, match="replay"):
        p.explain_generation(replace(task, targets=task.targets + 1), [0])
    with pytest.raises(ValueError, match="observation"):
        p.explain_generation(
            replace(task, missing_mask=torch.zeros_like(task.inputs, dtype=torch.bool)), [0]
        )
