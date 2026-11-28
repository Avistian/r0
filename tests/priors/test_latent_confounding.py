"""Independent latent-factor equations, split calibration and archived joint effects."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("family", ["gaussian", "laplace", "student-t"])
@pytest.mark.parametrize("engine", [np.random.PCG64, np.random.Philox])
@pytest.mark.parametrize("relative", [False, True])
def test_two_factor_literal_equations_and_support_only_scaling(
    family: str, engine: type[np.random.BitGenerator], relative: bool
) -> None:
    x = np.array(
        [[1.0, 7.0, 9.0], [3.0, 6.0, 8.0], [5.0, 5.0, 7.0], [-2.0, 4.0, 6.0], [9.0, 3.0, 5.0]]
    )
    y = np.array([2.0, 3.0, 6.0, -4.0, 10.0])
    support = [4, 0, 2]
    plan = p.LatentConfoundingPlan(
        (0, 2),
        ((0.2, -0.3), (0.4, 0.1)),
        (0.6, -0.2),
        latent_family=family,
        relative_to_support=relative,
    )
    rng, oracle = np.random.Generator(engine(17)), np.random.Generator(engine(17))
    actual_x, actual_y, record = p.apply_latent_confounding(
        plan,
        torch.tensor(x),
        torch.tensor(y),
        torch.tensor(support),
        rng=rng,
        task_type="regression",
    )
    raw = (
        oracle.normal(size=(5, 2))
        if family == "gaussian"
        else oracle.laplace(size=(5, 2))
        if family == "laplace"
        else oracle.standard_t(3, size=(5, 2))
    )
    z = (raw - raw[support].mean(axis=0)) / raw[support].std(axis=0, ddof=0)
    scales = x[support].std(axis=0, ddof=0) if relative else np.ones(3)
    y_scale = y[support].std(ddof=0) if relative else 1.0
    expected_x, expected_y = x.copy(), y.copy()
    for i in range(5):
        expected_x[i, 0] += (0.2 * z[i, 0] + 0.4 * z[i, 1]) * scales[0]
        expected_x[i, 2] += (-0.3 * z[i, 0] + 0.1 * z[i, 1]) * scales[2]
        expected_y[i] += (0.6 * z[i, 0] - 0.2 * z[i, 1]) * y_scale
    np.testing.assert_allclose(actual_x, expected_x, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(actual_x[:, 1], x[:, 1])
    assert record["raw_latent"] == raw.tolist()
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    changed_x, changed_y = x.copy(), y.copy()
    changed_x[[1, 3]] *= 100
    changed_y[[1, 3]] *= 100
    _, _, changed = p.apply_latent_confounding(
        plan,
        torch.tensor(changed_x),
        torch.tensor(changed_y),
        torch.tensor(support),
        rng=np.random.Generator(engine(17)),
        task_type="regression",
    )
    for field in (
        "raw_latent",
        "latent_fits",
        "feature_scales",
        "target_scale",
        "initial",
        "final",
    ):
        assert changed[field] == record[field]
    assert changed["binding"] != record["binding"]
    assert p.latent_confounding_from_dict(json.loads(json.dumps(asdict(plan)))) == plan


def test_zero_loadings_and_single_support_floor_still_draw_latent() -> None:
    plan = p.LatentConfoundingPlan((0,), ((0.0,),), (0.0,))
    inputs = torch.tensor([[5.0], [9.0], [-4.0]], dtype=torch.float64)
    targets = torch.tensor([2.0, 4.0, 7.0], dtype=torch.float64)
    rng = np.random.default_rng(5)
    before = snapshot_generator(rng)
    x, y, record = p.apply_latent_confounding(
        plan, inputs, targets, torch.tensor([0]), rng=rng, task_type="regression"
    )
    torch.testing.assert_close(x, inputs, rtol=0, atol=0)
    torch.testing.assert_close(y, targets, rtol=0, atol=0)
    assert record["latent_fits"][0]["population_std"] == 0
    assert record["latent_fits"][0]["effective_scale"] == 1e-8
    assert snapshot_generator(rng) != before


def test_atomic_failure_and_invalid_domains_preserve_stream_and_buffers() -> None:
    plan = p.LatentConfoundingPlan((0,), ((0.0,),), (1.7e308,), relative_to_support=False)
    inputs = torch.zeros((8, 1), dtype=torch.float64)
    targets = torch.full((8,), 1.7e308, dtype=torch.float64)
    rng = np.random.default_rng(19)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="nonfinite"):
        p.apply_latent_confounding(
            plan, inputs, targets, torch.tensor([0, 1, 2, 3]), rng=rng, task_type="regression"
        )
    torch.testing.assert_close(inputs, torch.zeros_like(inputs), rtol=0, atol=0)
    torch.testing.assert_close(targets, torch.full_like(targets, 1.7e308), rtol=0, atol=0)
    with pytest.raises(ValueError, match="regression"):
        p.apply_latent_confounding(
            plan, inputs, targets, torch.tensor([0, 1]), rng=rng, task_type="binary"
        )
    with pytest.raises(p.GenerationResourceError, match="limits"):
        p.apply_latent_confounding(
            plan,
            inputs,
            targets,
            torch.tensor([0, 1]),
            rng=rng,
            task_type="regression",
            limits=p.CausalLimits(parameters=1),
        )
    with pytest.raises(ValueError, match="continuous"):
        p.apply_latent_confounding(
            plan,
            inputs,
            targets,
            torch.tensor([0, 1]),
            rng=rng,
            task_type="regression",
            schema=(p.TrainingFeature("count"),),
        )
    assert snapshot_generator(rng) == before
    with pytest.raises(ValueError, match="plan"):
        p.LatentConfoundingPlan((0, 0), ((1.0, 2.0),), (1.0,))


@pytest.mark.parametrize("composed", [False, True])
def test_joint_effects_guarded_archive_original_truth_and_resume(
    tmp_path: Path, composed: bool
) -> None:
    plan = p.LatentConfoundingPlan((0, 2), ((0.3, -0.4), (0.1, 0.2)), (0.5, -0.2))
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.2 if composed else 0.0),
        confounding=plan,
        moments=(p.SupportMomentSpec(0),) if composed else (),
        query_shifts=(p.QueryShiftSpec(0, multiplier=1.5, offset=0.5),) if composed else (),
        encodings=(p.ColumnEncoding(2, "binary", cutpoints=(0.0,), vocabulary=("low", "high")),)
        if composed
        else (),
        imputations=(p.ImputationSpec(0, "mean"),) if composed else (),
        target_transform=p.SupportTargetTransformPlan() if composed else None,
        target_noise=p.TargetMixtureNoisePlan((p.TargetNoiseComponent(1.0, scale=0.1),))
        if composed
        else None,
    )
    recipe = p.LinearRecipe(
        rows=16, context_rows=8, features=3, signal_features=3, active_features=2
    )
    request = g.RunRequest(
        recipe,
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=observation,
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    generated = g.run_guarded(request, tmp_path)
    assert generated.returncode == 0, generated.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    original = p.generate_task(recipe, seed=31, task_id=0)
    restored = p.restore_observation_source(task)
    torch.testing.assert_close(restored.inputs, original.inputs, rtol=0, atol=0)
    torch.testing.assert_close(restored.targets, original.targets, rtol=0, atol=0)
    assert restored.target_origin == original.target_origin
    assert restored.feature_schema == original.feature_schema
    record = json.loads(task.recipe_json)
    assert record["observation"]["version"] == "r0-missing-observation-v10"
    assert observation.matches(record, p.CausalLimits())
    assert not replace(observation, confounding=replace(plan, relative_to_support=False)).matches(
        record, p.CausalLimits()
    )
    if composed:
        baseline = replace(observation, confounding=None).apply(original, p.CausalLimits())
        baseline_record = json.loads(baseline.recipe_json)["observation"]
        for field in ("target_transform", "target_noise", "initial", "final"):
            assert record["observation"][field] == baseline_record[field]
    with pytest.raises(ValueError, match="observed targets"):
        replace(task, targets=task.targets + 0.1)
    altered = json.loads(task.recipe_json)
    altered["observation"]["confounding"]["raw_latent"][0][0] += 1
    with pytest.raises(ValueError, match="metadata or identity"):
        replace(task, recipe_json=json.dumps(altered))
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
