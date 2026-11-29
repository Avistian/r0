"""GP-aware sampled hard bounds, soft laws, fixed-fit lineage and persisted custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gp_root_fixture import gp_root_recipe

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


def sample(source: Any, request: p.TypedInterventionPolicyRequest) -> p.SampledGPRootPolicy:
    return p.sample_gp_intervention_policy(
        source,
        request,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )


@pytest.fixture(scope="module", params=["functional", "native", "vector", "converted"])
def sources(request: pytest.FixtureRequest):
    original = gp_root_recipe(request.param)
    fitted = p.calibrate_gp_root_dag(
        original, calibration_rows=32, calibration_seed=61, calibration_task_id=67
    )
    query = p.realize_gp_root_calibration_query(fitted, seed=71, task_id=73)
    return request.param, (original, fitted, query)


@pytest.mark.parametrize("lifecycle", [0, 1, 2])
@pytest.mark.parametrize(
    ("mode", "bounds"),
    [("matched", "source-reference-population"), ("population", "independent-calibration-r0")],
)
def test_hard_gp_reference_clamps_literal_targets_and_fixed_calibration(
    sources: Any, lifecycle: int, mode: str, bounds: str
) -> None:
    family, chain = sources
    source = chain[lifecycle]
    current = source if isinstance(source, p.GPRootDAGRecipe) else source.original
    address = (
        p.InterventionPolicyLocation(0, "native-variable", variable=0, location="native-value")
        if family in ("native", "vector")
        else p.InterventionPolicyLocation(0, channels=(0, 1))
    )
    controls = p.TypedInterventionPolicyRequest(
        current.base,
        (1,),
        (address,),
        eligibility=(0,),
        count=1,
        mode=mode,
        population=11,
        reference_rows=16 if mode == "matched" else 9,
        reference_seed=current.source.seed,
        reference_task_id=current.source.task_id,
        bounds_lifecycle=bounds,
    )
    result = sample(source, controls)
    assert result.selected == (0,)
    assert result.reference is not None
    reference = np.asarray(result.reference.population.draw.values)
    width = 1 if family == "vector" else 2
    low, high = reference[:, :width].min(axis=0), reference[:, :width].max(axis=0)
    u = np.random.default_rng(2).random(width)
    clamps = (1 - u) * low + u * high
    np.testing.assert_array_equal(result.bounds[0].minimum, low)
    np.testing.assert_array_equal(result.bounds[0].maximum, high)
    task = p.generate_task(result, seed=current.source.seed, task_id=current.source.task_id)
    expected_inputs = np.asarray(result.runtime.population.draw.values).copy()
    expected_inputs[:, :width] = clamps
    expected = 2 * expected_inputs[:, 0] - expected_inputs[:, 1]
    if lifecycle:
        assert isinstance(source, (p.GPRootCalibration, p.GPRootCalibrationQuery))
        assert isinstance(result.runtime.base, (p.GPRootCalibration, p.GPRootCalibrationQuery))
        expected = (expected - source.calibration.center[0]) / source.calibration.scale[0]
        assert asdict(result.runtime.base.calibration) == asdict(source.calibration)
    np.testing.assert_allclose(task.inputs, expected_inputs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(task.targets, expected, rtol=0, atol=1e-12)
    assert asdict(result.source) == asdict(source)
    if mode == "matched":
        assert result.reference.population.population_id == current.source.population_id
        assert result.runtime.population.population_id == current.source.population_id
    else:
        expected_seed = int(np.random.default_rng(3).integers(2**63 - 1, size=1)[0])
        assert result.reference.seed == expected_seed
        assert result.reference.population.population_id != current.source.population_id
        assert result.runtime.population.population_id != result.reference.population.population_id


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
@pytest.mark.parametrize("law", ["normal-r0", "uniform-r0", "log-uniform-r0", "choice-r0"])
def test_soft_gp_root_laws_preserve_population_and_exact_matrix_draws(
    family: str, law: str
) -> None:
    source = gp_root_recipe(family)
    parameter = p.InterventionParameterLaw(
        0, ("matrix",), law, 0.2, 2.0, (-2.0, 4.0) if law == "choice-r0" else ()
    )
    controls = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        parameter_laws=(parameter,),
        mode="matched",
    )
    result = sample(source, controls)
    oracle = np.random.default_rng(2)
    raw = oracle.normal(size=4) if law == "normal-r0" else oracle.random(4)
    expected_matrix = (
        0.2 + 2 * raw
        if law in ("normal-r0", "uniform-r0")
        else np.exp((1 - raw) * np.log(0.2) + raw * np.log(2.0))
        if law == "log-uniform-r0"
        else np.where(raw < 0.5, -2.0, 4.0)
    ).reshape(2, 2)
    assert result.reference is None
    assert result.bounds == ()
    assert result.runtime.population.population_id == source.source.population_id
    task = p.generate_task(result, seed=47, task_id=59)
    expected_inputs = np.asarray(source.source.draw.values) @ expected_matrix.T
    np.testing.assert_allclose(task.inputs, expected_inputs, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        task.targets, 2 * expected_inputs[:, 0] - expected_inputs[:, 1], rtol=1e-13, atol=1e-13
    )
    assert result.final[1] == snapshot_generator(oracle)


def test_gp_policy_saved_recipe_trace_request_identity_and_resume(tmp_path: Path) -> None:
    source = gp_root_recipe("functional")
    controls = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0, 1)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        reference_rows=16,
        reference_seed=47,
        reference_task_id=59,
        bounds_lifecycle="source-reference-population",
    )
    result = sample(source, controls)
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(result))), limits=result.limits)
    assert asdict(decoded) == asdict(result)
    request = g.RunRequest(
        result, seed=47, start=59, count=1, group_size=1, max_seconds=90, max_bytes=50_000_000
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    generated = g.run_guarded(request, tmp_path)
    assert generated.returncode == 0, generated.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    p.validate_gp_policy_task(task, limits=result.limits)
    trace = p.explain_generation(task, [9, 2, 9], limits=result.limits)
    assert trace["kind"] == "sampled_gp_policy"
    with pytest.raises(ValueError, match="tensor differs"):
        p.validate_gp_policy_task(replace(task, targets=task.targets + 1), limits=result.limits)
    altered = asdict(result)
    altered["selected"] = (1,)
    with pytest.raises(ValueError, match="complete replay"):
        p.recipe_from_dict(altered, limits=result.limits)
    with pytest.raises(ValueError, match="one retained"):
        replace(request, count=2)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_gp_policy_preflight_and_late_failure_keep_all_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from r0.modules.priors.lib import gp_policy_sampling as module

    source = gp_root_recipe("functional")
    controls = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0, 1)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        reference_rows=16,
        reference_seed=48,
        reference_task_id=59,
        bounds_lifecycle="source-reference-population",
    )
    streams = [np.random.default_rng(i) for i in (1, 2, 3)]
    before = [snapshot_generator(r) for r in streams]

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("GP replay preceded identity rejection")

    with monkeypatch.context() as scope:
        scope.setattr(module, "decode_gp_intervention_source", forbidden)
        with pytest.raises(ValueError, match="identity"):
            p.sample_gp_intervention_policy(
                source,
                controls,
                selection_rng=streams[0],
                value_rng=streams[1],
                calibration_rng=streams[2],
            )
    assert [snapshot_generator(r) for r in streams] == before
    bad = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",), location=1e308, scale=1e308),),
        mode="matched",
    )
    with pytest.raises(ValueError, match="nonfinite"):
        p.sample_gp_intervention_policy(
            source, bad, selection_rng=streams[0], value_rng=streams[1], calibration_rng=streams[2]
        )
    assert [snapshot_generator(r) for r in streams] == before


def test_native_continuous_vector_policy_clamps_every_reference_channel() -> None:
    source = gp_root_recipe("native")
    request = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        (p.InterventionPolicyLocation(0, "native-variable", variable=0, location="native-value"),),
        eligibility=(0,),
        count=1,
        mode="matched",
        reference_rows=16,
    )
    policy = p.sample_typed_intervention_policy(
        request,
        selection_rng=np.random.default_rng(1),
        value_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
    )
    clamp = policy.runtime.interventions[0]
    assert isinstance(clamp, p.HardIntervention)
    assert clamp.channels == (0, 1)
    assert len(clamp.values) == 2
    task = p.generate_task(policy, seed=47, task_id=59)
    np.testing.assert_array_equal(task.inputs, np.tile(clamp.values, (16, 1)))
    np.testing.assert_allclose(
        task.targets, 2 * clamp.values[0] - clamp.values[1], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("field", ["bounds", "reference", "final", "raw", "runtime"])
def test_gp_policy_rejects_corrupted_retained_custody(field: str) -> None:
    source = gp_root_recipe("functional")
    controls = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0, 1)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        reference_rows=16,
        reference_seed=47,
        reference_task_id=59,
        bounds_lifecycle="source-reference-population",
    )
    result = sample(source, controls)
    raw = json.loads(json.dumps(asdict(result)))
    # These are output receipts, not sampling inputs. Replay must reject even
    # a structurally plausible replacement rather than silently recomputing it.
    raw[field] = None if field in ("reference", "runtime") else []
    with pytest.raises(ValueError, match="complete replay"):
        p.gp_policy_from_dict(raw, limits=result.limits)


def test_gp_policy_rejects_tighter_caller_budget_before_source_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from r0.modules.priors.lib import gp_policy_decoding as module

    source = gp_root_recipe("functional")
    controls = p.TypedInterventionPolicyRequest(
        source.base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",)),),
        mode="matched",
    )
    result = sample(source, controls)

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("source replay preceded caller budget rejection")

    monkeypatch.setattr(module, "decode_gp_intervention_source", forbidden)
    with pytest.raises(ValueError, match="limits"):
        p.gp_policy_from_dict(
            asdict(result),
            limits=replace(result.limits, working_bytes=result.limits.working_bytes - 1),
        )


@pytest.mark.parametrize("lifecycle", [0, 1, 2])
def test_gp_sampled_pair_retains_complete_source(sources: Any, lifecycle: int) -> None:
    _, chain = sources
    source = chain[lifecycle]
    current = source if isinstance(source, p.GPRootDAGRecipe) else source.original
    request = p.TypedInterventionPolicyRequest(
        current.base,
        (1,),
        kind="soft",
        eligibility=(0,),
        count=1,
        parameter_laws=(p.InterventionParameterLaw(0, ("matrix",)),),
        mode="matched",
    )
    policy = sample(source, request)
    pair = p.generate_gp_policy_pair(policy)
    card = p.compare_gp_policy_pair(pair.before, pair.after, limits=policy.limits)
    assert json.loads(pair.card_json) == json.loads(json.dumps(card))
    assert card["version"] == "sampled-gp-policy-pair-v1"
    assert card["observed_equalities"]["complete_source"]
    assert json.loads(pair.after.recipe_json)["recipe"]["version"] == policy.version
    with pytest.raises(ValueError, match="tensor differs"):
        p.compare_gp_policy_pair(
            replace(pair.before, targets=pair.before.targets + 1), pair.after, limits=policy.limits
        )


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_gp_categorical_policy_explicit_probabilities_and_stream_replay(engine: Any) -> None:
    population = p.realize_gp_columns(p.GPColumnRequest(rows=16), seed=47, task_id=59)
    base = p.NativeCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (),
                    p.FrozenLinearFunction(((-1.0,), (0.0,), (1.0,))),
                    p.JointRootBase("gaussian", 1),
                ),
                p.FrequencyVariableDomain(
                    "categorical", ("a", "b", "c"), "softmax", frequencies=(0.2, 0.3, 0.5)
                ),
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, 5.0, 11.0),)))
            ),
        ),
        ((0, 0),),
        (1, 0),
    )
    source = p.GPRootDAGRecipe(population, base, (p.GPRootBinding(0, (0,)),))
    request = p.TypedInterventionPolicyRequest(
        base,
        (1,),
        (
            p.InterventionPolicyLocation(
                0,
                "native-variable",
                variable=0,
                location="native-value",
                probabilities=(0.6, 0.3, 0.1),
            ),
        ),
        eligibility=(0,),
        count=1,
        mode="matched",
    )
    policy = p.sample_gp_intervention_policy(
        source,
        request,
        selection_rng=np.random.Generator(engine(3)),
        value_rng=np.random.Generator(engine(5)),
        calibration_rng=np.random.Generator(engine(7)),
    )
    chosen = int(
        np.searchsorted(
            np.cumsum([0.6, 0.3, 0.1]), np.random.Generator(engine(5)).random(), side="right"
        )
    )
    assert policy.reference is None
    assert policy.initial[2] == policy.final[2]
    task = p.generate_task(policy, seed=47, task_id=59)
    np.testing.assert_array_equal(task.inputs, chosen)
    np.testing.assert_allclose(task.targets, [2.0, 5.0, 11.0][chosen])
    policy.validate_replay()
