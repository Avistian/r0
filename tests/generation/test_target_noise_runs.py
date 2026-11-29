"""Target corruption survives archives without exposing original targets to predictors."""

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


@pytest.mark.parametrize("classification", [False, True])
def test_target_noise_archive_mask_source_and_resume(tmp_path: Path, classification: bool) -> None:
    task = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type="multiclass" if classification else "regression",
        classes=3 if classification else 0,
    )
    noise = (
        p.TargetNoisePlan("symmetric-flip", probability=1)
        if classification
        else p.TargetNoisePlan("student-t", scale=0.3, df=2)
    )
    observation = g.ObservationRequest(
        p.MissingnessPlan("mnar-target", (0,), intercept=-1), target_noise=noise
    )
    request = g.RunRequest(task, 27, 2, 60, 8000000, observation=observation)
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    result = g.run_guarded(request, tmp_path)
    assert result.returncode == 0, result.stderr
    for archive in tmp_path.rglob("data-*.zip"):
        for saved in g.load_group(archive):
            record = json.loads(saved.recipe_json)
            original = p.generate_task(task, seed=27, task_id=record["task_id"])
            restored = p.restore_observation_source(saved)
            torch.testing.assert_close(restored.targets, original.targets, rtol=0, atol=0)
            assert restored.target_origin == original.target_origin
            assert not torch.equal(saved.targets, original.targets)
            assert saved.target_origin == "observed-target-v1"
            assert saved.observation_truth is not None
            torch.testing.assert_close(
                saved.observation_truth.driver, original.targets.to(torch.float64)
            )
            uncorrupted = generate_requested(
                replace(request, observation=replace(observation, target_noise=None)),
                record["task_id"],
            )
            torch.testing.assert_close(saved.missing_mask, uncorrupted.missing_mask)
            assert record_matches(record, request, record["task_id"])
            with pytest.raises(ValueError, match="observed targets"):
                replace(saved, targets=original.targets)
            with zipfile.ZipFile(archive) as z:
                with np.load(
                    io.BytesIO(z.read(f"{record['task_id']}/predictor.npz")), allow_pickle=False
                ) as predictor:
                    assert set(predictor.files) == {
                        "context_x",
                        "context_y",
                        "query_x",
                        "context_missing",
                        "query_missing",
                    }
                with np.load(
                    io.BytesIO(z.read(f"{record['task_id']}/truth.npz")), allow_pickle=False
                ) as truth:
                    np.testing.assert_array_equal(
                        truth["observation_source_targets"], original.targets.numpy()
                    )
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_target_noise_composes_with_quantiles_and_rejects_unrequested_encoding() -> None:
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0),
        target_noise=p.TargetNoisePlan("gaussian", scale=0.2),
        quantiles=(p.QuantileColumnSpec(0, "quantile-uniform"),),
    )
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8), 27, 1, 30, 8000000, observation=observation
    )
    plain = generate_requested(request, 0)
    assert record_matches(json.loads(plain.recipe_json), request, 0)
    encoded_request = replace(
        request,
        observation=replace(
            observation, encodings=(p.ColumnEncoding(0, "binary", (0.5,), ("low", "high")),)
        ),
    )
    encoded = generate_requested(encoded_request, 0)
    record = json.loads(encoded.recipe_json)
    assert record_matches(record, encoded_request, 0)
    assert not record_matches(record, request, 0)
    restored = p.restore_observation_source(encoded)
    original = p.generate_task(request.recipe, seed=27, task_id=0)
    torch.testing.assert_close(restored.inputs, original.inputs, rtol=0, atol=0)
    torch.testing.assert_close(restored.targets, original.targets, rtol=0, atol=0)
