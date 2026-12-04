"""Public chain generation retains surgery across subsequent sampled policies."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from r0.modules import priors as p


def graph():
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0),),
        ((1, 0),),
    )


def append(
    parent: p.FunctionalCausalRecipe
    | p.NativeCausalRecipe
    | p.NativeVectorRecipe
    | p.ConvertedCausalRecipe
    | p.InterventionChain,
    request: p.TypedInterventionPolicyRequest,
    basis: str = "current",
):
    return p.sample_intervention_chain(
        parent,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(3),
        value_rng=np.random.default_rng(5),
        calibration_rng=np.random.default_rng(7),
    )


def test_soft_edit_keeps_previous_hard_clamp():
    base = graph()
    hard = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    first = append(base, hard)
    soft = replace(
        hard,
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(8.0,)),),
    )
    second = append(first, soft)
    before = p.generate_task(first, seed=13, task_id=17)
    after = p.generate_task(second, seed=13, task_id=17)
    assert torch.equal(before.inputs, after.inputs)
    assert torch.equal(before.targets, after.targets)
    assert torch.equal(after.targets, after.inputs[:, 0] * 2)


def test_current_bounds_observe_parent_clamp_but_origin_bounds_do_not():
    base = graph()
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    first = append(base, request)
    current = append(first, request, "current")
    original = append(first, request, "origin")
    change = first.steps[0].policy.runtime.interventions[0]
    assert isinstance(change, p.HardIntervention)
    value = change.values
    assert current.steps[-1].policy.bounds[0].minimum == value
    assert current.steps[-1].policy.bounds[0].maximum == value
    assert original.steps[-1].policy.bounds[0].minimum != value
    assert original.steps[-1].policy.bounds[0].maximum != value


def test_json_replay_and_parent_tampering():
    import json
    from dataclasses import asdict

    import pytest

    base = graph()
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    chain = append(append(base, request), request)
    document = json.loads(json.dumps(asdict(chain)))
    restored = p.recipe_from_dict(document)
    a = p.generate_task(chain, seed=13, task_id=17)
    b = p.generate_task(restored, seed=13, task_id=17)
    assert a.episode_id == b.episode_id
    assert torch.equal(a.targets, b.targets)
    document["steps"][1]["parent_id"] = "wrong"
    with pytest.raises(ValueError, match="parent"):
        p.recipe_from_dict(document)


def test_origin_parameter_basis_keeps_disjoint_parent_edits():
    base = graph()
    root = replace(
        base.nodes[0],
        function=p.FrozenLinearFunction(((1.0, 2.0),)),
        root=p.JointRootBase("gaussian", 2),
    )
    base = replace(base, nodes=(root, base.nodes[1]))
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        mode="matched",
        parameter_laws=(
            p.InterventionParameterLaw(0, ("matrix", "0", "0"), "choice-r0", choices=(5.0,)),
        ),
    )
    first = append(base, request)
    second = append(
        first,
        replace(
            request,
            parameter_laws=(
                p.InterventionParameterLaw(0, ("matrix", "0", "1"), "choice-r0", choices=(7.0,)),
            ),
        ),
        "origin",
    )
    expected = replace(
        base, nodes=(replace(root, function=p.FrozenLinearFunction(((5.0, 7.0),))), base.nodes[1])
    )
    actual = p.generate_task(second, seed=13, task_id=17)
    reference = p.generate_task(expected, seed=13, task_id=17)
    assert torch.equal(actual.inputs, reference.inputs)


def test_saved_run_request_reopens_exact_chain(tmp_path: Path):
    import json
    from dataclasses import asdict

    from r0.modules import generation as g

    base = graph()
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    chain = append(append(base, request), request)
    run = g.request_from_dict(
        {
            "recipe": json.loads(json.dumps(asdict(chain))),
            "seed": 13,
            "start": 17,
            "count": 1,
            "max_seconds": 30,
            "max_bytes": 8_000_000,
        }
    )
    result = g.run_generation(run, tmp_path)
    assert result.completed == 1, result
    saved = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    replay = p.generate_task(
        p.recipe_from_dict(json.loads(saved.recipe_json)["recipe"]), seed=13, task_id=17
    )
    assert saved.episode_id == replay.episode_id
    assert torch.equal(saved.inputs, replay.inputs)
    assert g.run_generation(run, tmp_path).attempted == 0


def categorical_request(family: str):
    base = graph()
    root = base.nodes[0]
    domain = p.VariableDomain("binary", ("no", "yes"), "threshold", (0.0,))
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, 5.0),)))
    if family == "native":
        source = p.NativeCausalRecipe(
            base.task,
            (p.NativeCausalNode(root, domain), p.NativeCausalNode(child, p.VariableDomain())),
            ((0, 0),),
            (1, 0),
        )
        address = p.InterventionPolicyLocation(
            0, "native-variable", variable=0, location="native-value", probabilities=(1.0, 0.0)
        )
    elif family == "vector":
        source = p.NativeVectorRecipe(
            base.task,
            (p.NativeVectorNode(root, (domain,)), p.NativeVectorNode(child, (p.VariableDomain(),))),
            ((0, 0),),
            (1, 0),
        )
        address = p.InterventionPolicyLocation(
            0, "native-variable", variable=0, location="native-value", probabilities=(1.0, 0.0)
        )
    else:
        converter = p.CategoricalConverter(
            "kind", 0, 1, ("no", "yes"), "neighbor_disc", ((-2.0,), (3.0,))
        )
        source = p.ConvertedCausalRecipe(
            base.task,
            (p.ConvertedCausalNode(root, (converter,)), p.ConvertedCausalNode(base.nodes[1])),
            (p.ConvertedReadout(0, capture="kind"),),
            p.ConvertedReadout(1, channel=0),
        )
        address = p.InterventionPolicyLocation(
            0,
            "capture",
            capture="kind",
            location="representation_and_capture",
            probabilities=(1.0, 0.0),
        )
    return source, p.TypedInterventionPolicyRequest(
        source, (1,), (address,), eligibility=(0,), count=1, mode="matched"
    )


def test_typed_categories_last_write_and_soft_clamp_custody():
    import json
    from dataclasses import asdict

    for family, expected in (("native", 5.0), ("vector", 5.0), ("converted", 6.0)):
        base, request = categorical_request(family)
        first = append(base, request)
        second = append(
            first,
            replace(request, locations=(replace(request.locations[0], probabilities=(0.0, 1.0)),)),
        )
        soft = replace(
            request,
            kind="soft",
            locations=(),
            parameter_laws=(
                p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(9.0,)),
            ),
        )
        third = append(second, soft)
        task = p.generate_task(third, seed=13, task_id=17)
        assert torch.equal(task.targets, torch.full((16,), expected, dtype=torch.float64))
        trace = p.explain_generation(task, [7, 0, 7])
        nodes = {node["id"]: node for node in trace["nodes"]}
        seen: set[str] = set()
        for node in trace["nodes"]:
            assert all(parent in seen for parent in node["parents"])
            seen.add(node["id"])
        assert nodes["current:targets"]["values"] == [[expected]] * 3
        assert torch.equal(
            torch.tensor(nodes["current:inputs"]["values"], dtype=task.inputs.dtype),
            task.inputs[[7, 0, 7]],
        )
        assert torch.equal(
            torch.tensor(nodes["parent:inputs"]["values"], dtype=task.inputs.dtype),
            task.inputs[[7, 0, 7]],
        )
        restored = p.recipe_from_dict(json.loads(json.dumps(asdict(third))))
        assert task.episode_id == p.generate_task(restored, seed=13, task_id=17).episode_id


def test_original_independent_target_calibration_is_retained():
    import json

    original = graph()
    base = p.CalibratedFunctionalCausalRecipe(
        original.task, original.nodes, original.observed, original.target, calibration_rows=32
    )
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        mode="matched",
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(9.0,)),),
    )
    chain = append(base, request)
    before = p.generate_task(base, seed=13, task_id=17)
    after = p.generate_task(chain, seed=13, task_id=17)
    trace = p.explain_generation(after, [2, 9])
    nodes = {node["id"]: node for node in trace["nodes"]}
    assert torch.equal(
        torch.tensor(nodes["current:targets"]["values"], dtype=after.targets.dtype),
        after.targets[[2, 9], None],
    )
    assert (
        json.loads(before.mechanism_json)["calibration"]
        == json.loads(after.mechanism_json)["calibration"]
    )


def test_source_reference_keeps_current_population_and_original_rows():
    base = graph()
    soft = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        mode="population",
        population=7,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(3.0,)),),
    )
    first = append(base, soft)
    source = p.generate_task(first, seed=13, task_id=17)
    hard = replace(
        soft,
        kind="hard",
        mode="matched",
        parameter_laws=(),
        locations=(p.InterventionPolicyLocation(0, channels=(0,)),),
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=13,
        reference_task_id=17,
    )
    second = append(first, hard)
    bounds = second.steps[-1].policy.bounds[0]
    assert bounds.minimum == (float(source.inputs[:, 0].min()),)
    assert bounds.maximum == (float(source.inputs[:, 0].max()),)
    target = p.generate_task(second, seed=13, task_id=17)
    original = p.generate_task(base, seed=13, task_id=17)
    assert torch.equal(target.context_indices, original.context_indices)
    assert torch.equal(target.query_indices, original.query_indices)


def test_first_step_reuses_sampler_draws_and_rejections_preserve_rng():
    from copy import deepcopy

    import pytest

    base = graph()
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    direct_rngs = [np.random.default_rng(s) for s in (3, 5, 7)]
    chain_rngs = [np.random.default_rng(s) for s in (3, 5, 7)]
    direct = p.sample_typed_intervention_policy(
        request,
        selection_rng=direct_rngs[0],
        value_rng=direct_rngs[1],
        calibration_rng=direct_rngs[2],
    )
    chain = p.sample_intervention_chain(
        base,
        request,
        selection_rng=chain_rngs[0],
        value_rng=chain_rngs[1],
        calibration_rng=chain_rngs[2],
    )
    from dataclasses import asdict

    contextual, ordinary = asdict(chain.steps[0].policy), asdict(direct)
    contextual.pop("version")
    ordinary.pop("version")
    assert contextual == ordinary
    assert [r.bit_generator.state for r in direct_rngs] == [
        r.bit_generator.state for r in chain_rngs
    ]
    saved = [deepcopy(r.bit_generator.state) for r in chain_rngs]
    with pytest.raises(ValueError, match="basis"):
        p.sample_intervention_chain(
            chain,
            request,
            basis="invalid",
            selection_rng=chain_rngs[0],
            value_rng=chain_rngs[1],
            calibration_rng=chain_rngs[2],
        )
    assert [r.bit_generator.state for r in chain_rngs] == saved


def test_chain_decoder_rejects_receipt_changes_and_excessive_depth():
    import json
    from copy import deepcopy
    from dataclasses import asdict

    import pytest

    base = graph()
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    chain = append(append(base, request), request)
    record = json.loads(json.dumps(asdict(chain)))
    changed = deepcopy(record)
    changed["steps"][1]["policy"]["bounds"][0]["maximum"][0] += 1
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(changed)
    changed = deepcopy(record)
    changed["steps"] = [record["steps"][0]] * 17
    with pytest.raises(ValueError, match="step limit"):
        p.recipe_from_dict(changed)
    with pytest.raises(ValueError, match="limit"):
        p.recipe_from_dict(record, limits=p.CausalLimits(parameters=10))


def test_sampled_kernel_custody_is_retained_across_origin_basis_edits():
    import json
    from dataclasses import asdict

    sampled = p.sample_feature_conv1d(
        p.FeatureConv1DRequest(
            1,
            1,
            (p.Conv1DLayerPrior((p.Conv1DGeometry(1, 1),), activations=(p.CausalActivation(),)),),
        ),
        named_rng=np.random.default_rng(51),
        raw_rng=np.random.default_rng(52),
    )
    original = graph()
    base = replace(
        original, nodes=(replace(original.nodes[0], function=sampled), original.nodes[1])
    )
    path = ("function", "layers", "0", "kernel")
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        mode="matched",
        parameter_laws=(p.InterventionParameterLaw(0, path, "choice-r0", choices=(5.0,)),),
    )
    first = append(base, request, "origin")
    second = append(
        first,
        replace(
            request,
            parameter_laws=(p.InterventionParameterLaw(0, path, "choice-r0", choices=(7.0,)),),
        ),
        "origin",
    )
    assert isinstance(second.origin, p.FunctionalCausalRecipe)
    assert second.origin.nodes[0].function == sampled
    actual = p.generate_task(second, seed=13, task_id=17)
    baseline = p.generate_task(original, seed=13, task_id=17)
    assert torch.allclose(actual.inputs, baseline.inputs * 7 + sampled.function.layers[0].bias[0])
    replay = p.generate_task(
        p.recipe_from_dict(json.loads(json.dumps(asdict(second)))), seed=13, task_id=17
    )
    assert replay.episode_id == actual.episode_id


def test_state_and_readout_have_distinct_ordered_addresses():
    base = graph()
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    first = append(base, request)
    changed = replace(request, locations=(replace(request.locations[0], location="state"),))
    second = p.sample_intervention_chain(
        first,
        changed,
        basis="origin",
        selection_rng=np.random.default_rng(3),
        value_rng=np.random.default_rng(23),
        calibration_rng=np.random.default_rng(7),
    )
    first_cut = first.steps[0].policy.runtime.interventions[0]
    second_cut = second.steps[-1].policy.runtime.interventions[0]
    assert isinstance(first_cut, p.HardIntervention)
    assert isinstance(second_cut, p.HardIntervention)
    readout, state = first_cut.values[0], second_cut.values[0]
    assert readout != state
    task = p.generate_task(second, seed=13, task_id=17)
    assert torch.equal(task.inputs[:, 0], torch.full((16,), readout, dtype=torch.float64))
    assert torch.equal(task.targets, torch.full((16,), 2 * state, dtype=torch.float64))
