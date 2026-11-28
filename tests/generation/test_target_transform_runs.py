"""Target maps retain original units/values and replay through saved task runs."""

import io
import json
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches


@pytest.mark.parametrize("noise", [None, p.TargetNoisePlan("gaussian", scale=0.3)])
def test_transform_archive_original_driver_and_noise_order(
    tmp_path: Path, noise: p.TargetNoisePlan | None
) -> None:
    recipe = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    transform = p.TargetTransformPlan(
        (p.MeasurementStage("affine", (0,), (("scale", 2.0), ("shift", 3.0))),),
        source_units="m",
        observed_units="scaled-m",
    )
    observation = g.ObservationRequest(
        p.MissingnessPlan("mnar-target", (0,), intercept=-1),
        target_transform=transform,
        target_noise=noise,
    )
    request = g.RunRequest(recipe, 27, 2, 60, 8000000, observation=observation)
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    run = g.run_generation(request, tmp_path)
    assert run.completed == 2
    assert g.run_generation(request, tmp_path).attempted == 0
    for archive in tmp_path.rglob("data-*.zip"):
        for saved in g.load_group(archive):
            record = json.loads(saved.recipe_json)
            task_id = record["task_id"]
            original = p.generate_task(recipe, seed=27, task_id=task_id)
            restored = p.restore_observation_source(saved)
            assert torch.equal(restored.targets, original.targets)
            assert restored.target_origin == original.target_origin
            assert record["observation"]["version"] == "r0-missing-observation-v6"
            assert record["observation"]["target_transform"]["plan"]["source_units"] == "m"
            noise_only = generate_requested(
                replace(request, observation=replace(observation, target_transform=None)), task_id
            )
            expected = 2 * original.targets + 3 + (noise_only.targets - original.targets)
            torch.testing.assert_close(saved.targets, expected, rtol=1e-14, atol=1e-14)
            assert saved.missing_mask is not None
            assert noise_only.missing_mask is not None
            assert torch.equal(saved.missing_mask, noise_only.missing_mask)
            assert saved.observation_truth is not None
            assert saved.observation_truth.driver is not None
            assert torch.equal(saved.observation_truth.driver, original.targets)
            assert record_matches(record, request, task_id)
            assert not record_matches(
                record,
                replace(request, observation=replace(observation, target_transform=None)),
                task_id,
            )
            with pytest.raises(ValueError, match="observed targets"):
                replace(saved, targets=original.targets)
            with zipfile.ZipFile(archive) as z:
                with np.load(
                    io.BytesIO(z.read(f"{task_id}/truth.npz")), allow_pickle=False
                ) as truth:
                    np.testing.assert_array_equal(
                        truth["observation_source_targets"], original.targets.numpy()
                    )
                with np.load(
                    io.BytesIO(z.read(f"{task_id}/predictor.npz")), allow_pickle=False
                ) as predictor:
                    assert "observation_source_targets" not in predictor.files
