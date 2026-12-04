"""GP-bound policy prefixes retain real roots, previous clamps and fixed fits."""

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from gp_root_fixture import gp_root_recipe

from r0.modules import priors as p


def append(
    parent: p.GPRootDAGRecipe
    | p.GPRootCalibration
    | p.GPRootCalibrationQuery
    | p.GPInterventionChain,
    request: p.TypedInterventionPolicyRequest,
    basis: str = "current",
):
    return p.sample_gp_intervention_chain(
        parent,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )


def controls(source: p.GPRootDAGRecipe):
    locations = (p.InterventionPolicyLocation(0, channels=(0, 1)),)
    if isinstance(source.base, (p.NativeCausalRecipe, p.NativeVectorRecipe)):
        locations = tuple(
            p.InterventionPolicyLocation(0, "native-variable", variable=i, location="native-value")
            for i in range(2 if isinstance(source.base, p.NativeVectorRecipe) else 1)
        )
    return p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        locations,
        eligibility=(0,),
        count=1,
        mode="matched",
        reference_rows=16,
        reference_seed=47,
        reference_task_id=59,
        bounds_lifecycle="source-reference-population",
    )


def test_gp_hard_soft_current_bounds_keep_clamps_and_original_draws():
    source = gp_root_recipe("functional")
    request = controls(source)
    first = append(source, request)
    soft = replace(
        request,
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(8.0,)),),
    )
    second = append(first, soft)
    current = append(second, request)
    original = append(second, request, "origin")
    before = p.generate_task(first, seed=47, task_id=59)
    after = p.generate_task(second, seed=47, task_id=59)
    np.testing.assert_array_equal(before.inputs, after.inputs)
    expected = np.asarray(source.source.draw.values)
    low, high = expected.min(axis=0), expected.max(axis=0)
    literal = (1 - np.random.default_rng(2).random(2)) * low + np.random.default_rng(2).random(
        2
    ) * high
    np.testing.assert_array_equal(after.inputs, np.tile(literal, (16, 1)))
    np.testing.assert_array_equal(current.steps[-1].policy.bounds[0].minimum, literal)
    np.testing.assert_array_equal(current.steps[-1].policy.bounds[0].maximum, literal)
    np.testing.assert_array_equal(original.steps[-1].policy.bounds[0].minimum, low)
    np.testing.assert_array_equal(original.steps[-1].policy.bounds[0].maximum, high)
    assert current.steps[-1].parent_id == second.identity
    assert current.steps[-1].population == source.source


def test_fresh_then_matched_chain_keeps_actual_gp_population():
    source = gp_root_recipe("functional")
    request = controls(source)
    soft = replace(
        request,
        kind="soft",
        locations=(),
        mode="population",
        population=11,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(2.0,)),),
    )
    first = append(source, soft)
    second = append(first, replace(soft, mode="matched"))
    assert first.steps[-1].population.population_id != source.source.population_id
    assert second.steps[-1].population == first.steps[-1].population
    actual = p.generate_task(second, seed=47, task_id=59)
    roots = np.asarray(first.steps[-1].population.draw.values)
    np.testing.assert_array_equal(actual.inputs, roots @ np.full((2, 2), 2.0))
    reused = append(second, replace(request, mode="population", population=11))
    assert reused.steps[-1].population == first.steps[-1].population
    from_origin = append(second, request, "origin")
    assert from_origin.steps[-1].reference_population == source.source
    np.testing.assert_array_equal(
        from_origin.steps[-1].policy.bounds[0].minimum,
        np.asarray(source.source.draw.values).min(axis=0),
    )
    third = append(second, request)
    assert third.steps[-1].reference_population == first.steps[-1].population
    np.testing.assert_array_equal(
        third.steps[-1].policy.bounds[0].minimum, np.asarray(actual.inputs).min(axis=0)
    )
    np.testing.assert_array_equal(
        third.steps[-1].policy.bounds[0].maximum, np.asarray(actual.inputs).max(axis=0)
    )
    independent = replace(
        request,
        bounds_lifecycle="independent-calibration-r0",
        reference_rows=9,
        reference_task_id=101,
    )
    fourth = append(third, independent)
    assert fourth.steps[-1].reference_population is not None
    assert fourth.steps[-1].reference_population.request.rows == 9
    assert fourth.steps[-1].population == first.steps[-1].population
    assert fourth.steps[-1].policy.bounds[0].minimum == fourth.steps[-1].policy.bounds[0].maximum


def test_calibrated_query_chain_preserves_full_source_and_fixed_fit():
    from dataclasses import asdict

    original = gp_root_recipe("functional")
    fitted = p.calibrate_gp_root_dag(
        original, calibration_rows=32, calibration_seed=61, calibration_task_id=67
    )
    query = p.realize_gp_root_calibration_query(fitted, seed=71, task_id=73)
    for source in (fitted, query):
        base = source.original
        request = replace(
            controls(base), reference_seed=base.source.seed, reference_task_id=base.source.task_id
        )
        first = append(source, request)
        second = append(first, request)
        assert asdict(second.source) == asdict(source)
        task = p.generate_task(second, seed=base.source.seed, task_id=base.source.task_id)
        raw = np.asarray(task.inputs) @ np.asarray([2.0, -1.0])
        expected = (raw - source.calibration.center[0]) / source.calibration.scale[0]
        np.testing.assert_allclose(task.targets, expected, rtol=0, atol=1e-12)
        assert second.steps[-1].population == base.source
        if isinstance(source, p.GPRootCalibrationQuery):
            import pytest

            with pytest.raises(ValueError, match="identity"):
                p.generate_task(second, seed=original.source.seed, task_id=original.source.task_id)


def test_all_gp_runtime_families_preserve_clamps_after_soft_edits():
    for family in ("native", "vector", "converted"):
        source = gp_root_recipe(family)
        request = controls(source)
        if family in ("native", "vector"):
            request = replace(
                request,
                locations=tuple(
                    p.InterventionPolicyLocation(
                        0, "native-variable", variable=i, location="native-value"
                    )
                    for i in range(2 if family == "vector" else 1)
                ),
            )
        first = append(source, request)
        soft = replace(
            request,
            kind="soft",
            locations=(),
            parameter_laws=(
                p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(8.0,)),
            ),
        )
        second = append(first, soft)
        before = p.generate_task(first, seed=47, task_id=59)
        after = p.generate_task(second, seed=47, task_id=59)
        np.testing.assert_array_equal(before.inputs, after.inputs)
        np.testing.assert_array_equal(before.targets, after.targets)


def test_saved_gp_chain_replay_tampering_and_source_identity(tmp_path: Path):
    import json
    from copy import deepcopy
    from dataclasses import asdict

    import pytest

    from r0.modules import generation as g

    source = gp_root_recipe("functional")
    first = append(source, controls(source))
    chain = append(first, controls(source))
    task = p.generate_task(chain, seed=47, task_id=59)
    record = json.loads(task.recipe_json)
    restored = p.recipe_from_dict(record["recipe"])
    replay = p.generate_task(restored, seed=47, task_id=59)
    assert replay.recipe_json == task.recipe_json
    assert replay.episode_id == task.episode_id
    np.testing.assert_array_equal(replay.targets, task.targets)
    result = g.run_generation(
        g.RunRequest(
            restored,
            seed=47,
            start=59,
            count=1,
            group_size=1,
            max_seconds=30,
            max_bytes=8 * 1024**2,
        ),
        tmp_path,
    )
    assert result.completed == 1, result
    saved = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    assert saved.recipe_json == task.recipe_json
    assert (
        g.run_generation(
            g.RunRequest(
                restored,
                seed=47,
                start=59,
                count=1,
                group_size=1,
                max_seconds=30,
                max_bytes=8 * 1024**2,
            ),
            tmp_path,
        ).attempted
        == 0
    )
    for field in ("parent", "basis", "bounds", "roots", "source"):
        raw = deepcopy(record["recipe"])
        if field == "parent":
            raw["steps"][1]["parent_id"] = "wrong"
        elif field == "basis":
            raw["steps"][1]["basis"] = "origin"
        elif field == "bounds":
            raw["steps"][1]["policy"]["bounds"][0]["minimum"][0] += 1
        elif field == "roots":
            raw["steps"][1]["population"]["draw"]["values"][0][0] += 1
        else:
            raw["source"]["source"]["seed"] += 1
        with pytest.raises(ValueError, match="replay|differs|identity"):
            p.recipe_from_dict(raw)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(chain, seed=48, task_id=59)
    assert asdict(chain.source) == asdict(source)


def test_gp_chain_refusals_do_not_advance_caller_streams():
    import json
    from dataclasses import asdict

    import pytest

    source = gp_root_recipe("functional")
    request = controls(source)
    first = append(source, request)
    independent = replace(
        request,
        bounds_lifecycle="independent-calibration-r0",
        reference_rows=9,
        reference_task_id=101,
    )
    second = append(first, independent)
    streams = dict(
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )
    before = [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams.values()]
    with pytest.raises(ValueError, match="collides"):
        p.sample_gp_intervention_chain(
            second,
            independent,
            selection_rng=streams["selection_rng"],
            value_rng=streams["value_rng"],
            calibration_rng=streams["calibration_rng"],
        )
    assert [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams.values()] == before
    with pytest.raises(ValueError, match="non-GP"):
        p.sample_gp_intervention_chain(
            cast(Any, source.base),
            request,
            selection_rng=streams["selection_rng"],
            value_rng=streams["value_rng"],
            calibration_rng=streams["calibration_rng"],
        )
    assert [json.dumps(r.bit_generator.state, sort_keys=True) for r in streams.values()] == before
    raw = asdict(second)
    with pytest.raises(ValueError, match="limit|budget|exceed"):
        p.recipe_from_dict(raw, limits=p.CausalLimits(parameters=1))
    raw["steps"] = raw["steps"] * 17
    with pytest.raises(ValueError, match="step limit"):
        p.recipe_from_dict(raw)


def test_gp_capture_last_write_survives_later_soft_equation():
    population = p.realize_gp_columns(p.GPColumnRequest(rows=16), seed=47, task_id=59)
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, active_features=1, signal_features=1)
    base = p.ConvertedCausalRecipe(
        task,
        (
            p.ConvertedCausalNode(
                p.FunctionalCausalNode(
                    (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
                ),
                (
                    p.CategoricalConverter(
                        "kind", 0, 1, ("no", "yes"), "neighbor_disc", ((-2.0,), (3.0,))
                    ),
                ),
            ),
            p.ConvertedCausalNode(p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),)))),
        ),
        (p.ConvertedReadout(0, capture="kind"),),
        p.ConvertedReadout(1, channel=0),
    )
    source = p.GPRootDAGRecipe(population, base, (p.GPRootBinding(0, (0,)),))
    address = p.InterventionPolicyLocation(
        0,
        "capture",
        capture="kind",
        location="representation_and_capture",
        probabilities=(1.0, 0.0),
    )
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (address,),
        eligibility=(0,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=47,
        reference_task_id=59,
    )
    first = append(source, request)
    second = append(
        first, replace(request, locations=(replace(address, probabilities=(0.0, 1.0)),))
    )
    third = append(
        second,
        replace(
            request,
            kind="soft",
            locations=(),
            parameter_laws=(
                p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(9.0,)),
            ),
        ),
    )
    generated = p.generate_task(third, seed=47, task_id=59)
    np.testing.assert_array_equal(generated.inputs, np.ones((16, 1)))
    np.testing.assert_array_equal(generated.targets, np.full(16, 6.0))
    assert all(step.reference_population is None for step in third.steps)


def test_current_gp_kernel_paths_keep_original_sampled_custody():
    sampled = p.sample_feature_conv1d(
        p.FeatureConv1DRequest(
            1,
            1,
            (p.Conv1DLayerPrior((p.Conv1DGeometry(1, 1),), activations=(p.CausalActivation(),)),),
        ),
        named_rng=np.random.default_rng(51),
        raw_rng=np.random.default_rng(52),
    )
    population = p.realize_gp_columns(p.GPColumnRequest(rows=16), seed=47, task_id=59)
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, active_features=1, signal_features=1)
    base = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode((), sampled, p.JointRootBase("gaussian", 1)),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0),),
        ((1, 0),),
    )
    source = p.GPRootDAGRecipe(population, base, (p.GPRootBinding(0, (0,)),))
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        mode="matched",
        parameter_laws=(
            p.InterventionParameterLaw(
                0, ("function", "layers", "0", "kernel"), "choice-r0", choices=(5.0,)
            ),
        ),
    )
    first = append(source, request)
    current = first.steps[-1].policy.runtime.effective_runtime()
    second = append(
        first,
        replace(
            request,
            base=current,
            parameter_laws=(
                p.InterventionParameterLaw(
                    0, ("layers", "0", "kernel"), "choice-r0", choices=(7.0,)
                ),
            ),
        ),
    )
    actual = p.generate_task(second, seed=47, task_id=59)
    np.testing.assert_allclose(
        actual.inputs[:, 0],
        np.asarray(population.draw.values)[:, 0] * 7 + sampled.function.layers[0].bias[0],
    )
    assert second.source == source
