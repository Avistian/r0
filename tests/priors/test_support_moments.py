"""Support-only moments, frozen query transforms and observation transport."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def test_literal_support_moments_clipping_and_query_invariance() -> None:
    values = torch.tensor(
        [[1.0, 7.0], [100.0, 8.0], [5.0, 9.0], [-100.0, 10.0]], dtype=torch.float64
    )
    context = torch.tensor([0, 2])
    specs = (p.SupportMomentSpec(0, clip_sigma=2.0),)
    result, receipt = p.apply_support_moments(specs, values, context)
    torch.testing.assert_close(
        result[:, 0], torch.tensor([-1.0, 2.0, 1.0, -2.0], dtype=torch.float64), rtol=0, atol=0
    )
    torch.testing.assert_close(result[:, 1], values[:, 1], rtol=0, atol=0)
    fit = receipt["fits"][0]
    assert (fit["mean"], fit["population_std"], fit["lower"], fit["upper"]) == (3.0, 2.0, -1.0, 7.0)
    changed = values.clone()
    changed[[1, 3], 0] = torch.tensor([1e50, -1e50], dtype=torch.float64)
    second, frozen = p.apply_support_moments(specs, changed, context)
    assert frozen == receipt
    torch.testing.assert_close(second, result, rtol=0, atol=0)
    assert (
        p.support_moment_specs_from_dict(json.loads(json.dumps([asdict(s) for s in specs])))
        == specs
    )


def test_constant_support_floor_and_clip_only() -> None:
    values = torch.tensor([[5.0], [5.0], [9.0]], dtype=torch.float64)
    context = torch.tensor([0, 1])
    result, receipt = p.apply_support_moments(
        (p.SupportMomentSpec(0, scale_floor=2.0),), values, context
    )
    torch.testing.assert_close(
        result[:, 0], torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64), rtol=0, atol=0
    )
    assert receipt["fits"][0]["population_std"] == 0
    clipped, _ = p.apply_support_moments(
        (p.SupportMomentSpec(0, standardize=False, clip_sigma=1.0, scale_floor=2.0),),
        values,
        context,
    )
    torch.testing.assert_close(
        clipped[:, 0], torch.tensor([5.0, 5.0, 7.0], dtype=torch.float64), rtol=0, atol=0
    )


@pytest.mark.parametrize("indices", [[0, 0], [-1], [3], []])
def test_invalid_context_rejected(indices: list[int]) -> None:
    with pytest.raises(ValueError, match="context rows"):
        p.apply_support_moments(
            (p.SupportMomentSpec(0),),
            torch.ones((3, 1), dtype=torch.float64),
            torch.tensor(indices, dtype=torch.int64),
        )


def test_resource_and_typed_column_rejected() -> None:
    values = torch.ones((3, 1), dtype=torch.float64)
    with pytest.raises(ValueError, match="workspace"):
        p.apply_support_moments(
            (p.SupportMomentSpec(0),),
            values,
            torch.tensor([0]),
            limits=p.CausalLimits(working_bytes=1),
        )
    with pytest.raises(ValueError, match="continuous"):
        p.apply_support_moments(
            (p.SupportMomentSpec(0),), values, torch.tensor([0]), (p.TrainingFeature("count"),)
        )


def test_all_observation_stages_archive_resume_and_request_binding(tmp_path: Path) -> None:
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.2),
        moments=(p.SupportMomentSpec(0, clip_sigma=2.0),),
        quantiles=(p.QuantileColumnSpec(1, "quantile-uniform"),),
        measurements=(p.MeasurementStage("poisson-count", (0,)),),
        encodings=(p.ColumnEncoding(0, "count"),),
        target_noise=p.TargetNoisePlan("gaussian", scale=0.1),
        target_transform=p.TargetTransformPlan((p.MeasurementStage("tanh", (0,)),)),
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
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    record = json.loads(task.recipe_json)
    assert record["observation"]["version"] == "r0-missing-observation-v7"
    assert observation.matches(record, p.CausalLimits())
    assert not replace(observation, moments=(p.SupportMomentSpec(0, clip_sigma=3.0),)).matches(
        record, p.CausalLimits()
    )
    restored = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(restored.inputs, expected.inputs, rtol=0, atol=0)
    torch.testing.assert_close(restored.targets, expected.targets, rtol=0, atol=0)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_large_finite_support_and_nonfinite_query_transform() -> None:
    values = torch.tensor([[-1e308], [1e308]], dtype=torch.float64)
    mapped, receipt = p.apply_support_moments(
        (p.SupportMomentSpec(0),), values, torch.tensor([0, 1])
    )
    torch.testing.assert_close(
        mapped[:, 0], torch.tensor([-1.0, 1.0], dtype=torch.float64), rtol=0, atol=0
    )
    assert receipt["fits"][0]["population_std"] == 1e308
    with pytest.raises(ValueError, match="output is nonfinite"):
        p.apply_support_moments((p.SupportMomentSpec(0),), values, torch.tensor([0]))
