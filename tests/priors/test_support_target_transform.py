"""Support target normalization, query-invariant calibration and observation replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("post", [False, True])
def test_literal_target_moments_and_frozen_query_fit(post: bool) -> None:
    plan = p.SupportTargetTransformPlan(
        post=p.TargetTransformPlan((p.MeasurementStage("tanh", (0,)),)) if post else None
    )
    targets = torch.tensor([1.0, 9.0, 5.0, -3.0], dtype=torch.float64)
    result, fit = p.apply_support_target_transform(
        plan, targets, torch.tensor([0, 2]), task_type="regression"
    )
    expected = np.array([-1.0, 3.0, 1.0, -3.0])
    if post:
        expected = np.tanh(expected)
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)
    changed = targets.clone()
    changed[[1, 3]] = torch.tensor([100.0, -100.0], dtype=torch.float64)
    _, second = p.apply_support_target_transform(
        plan, changed, torch.tensor([0, 2]), task_type="regression"
    )
    assert second == fit
    assert fit["calibration_rows"] == [0, 2]
    assert fit["fits"][0]["mean"] == 3.0
    assert fit["fits"][0]["population_std"] == 2.0
    assert p.target_transform_from_dict(json.loads(json.dumps(asdict(plan)))) == plan


def test_constant_support_floor_clipping_and_rejections() -> None:
    plan = p.SupportTargetTransformPlan(scale_floor=2.0, clip_sigma=1.0)
    result, fit = p.apply_support_target_transform(
        plan,
        torch.tensor([5.0, 9.0, 5.0], dtype=torch.float64),
        torch.tensor([0, 2]),
        task_type="regression",
    )
    torch.testing.assert_close(
        result, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), rtol=0, atol=0
    )
    assert fit["fits"][0]["population_std"] == 0
    with pytest.raises(ValueError, match="regression"):
        p.apply_support_target_transform(
            plan,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
            torch.tensor([0]),
            task_type="binary",
        )
    with pytest.raises(ValueError, match="unfitted"):
        p.target_transform_from_dict({**asdict(plan), "post": asdict(plan)})
    with pytest.raises(ValueError, match="support target transform fields"):
        p.target_transform_from_dict({**asdict(plan), "unknown": 1})


@pytest.mark.parametrize("noise", [False, True])
def test_support_target_archive_imputation_resume_and_request_binding(
    tmp_path: Path, noise: bool
) -> None:
    plan = p.SupportTargetTransformPlan(source_units="source score")
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.2),
        target_transform=plan,
        target_noise=p.TargetNoisePlan("gaussian", scale=0.1) if noise else None,
        imputations=(p.ImputationSpec(0, "constant", value=0.0),),
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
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
    original = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(original.targets, expected.targets, rtol=0, atol=0)
    if not noise:
        support = expected.targets[expected.context_indices].numpy()
        normalized = (expected.targets.numpy() - support.mean()) / support.std(ddof=0)
        np.testing.assert_allclose(task.targets, normalized, rtol=1e-13, atol=1e-13)
    record = json.loads(task.recipe_json)
    fit = record["observation"]["target_transform"]["calibration"]
    assert fit["calibration_rows"] == [int(i) for i in original.context_indices]
    assert observation.matches(record, p.CausalLimits())
    assert not replace(observation, target_transform=replace(plan, scale_floor=0.1)).matches(
        record, p.CausalLimits()
    )
    with pytest.raises(ValueError, match="observed targets"):
        replace(task, targets=task.targets + 1)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
