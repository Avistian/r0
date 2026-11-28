"""Observed-support fit oracles, query isolation, typed fills and archive custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize("strategy", ["mean", "median", "constant", "sampled-support", "gaussian"])
def test_literal_observed_support_fit(strategy: str) -> None:
    values = torch.tensor(
        [[1.0, 2.0], [999.0, 3.0], [5.0, 4.0], [-999.0, 5.0]], dtype=torch.float64
    )
    mask = torch.tensor([[False, False], [True, False], [False, False], [True, True]])
    spec = p.ImputationSpec(0, strategy, value=7.0 if strategy == "constant" else 0.0)
    oracle = np.random.default_rng(13)
    if strategy == "sampled-support":
        expected = np.array([1.0, 5.0])[oracle.integers(2, size=2)]
    elif strategy == "gaussian":
        expected = 3 + 2 * oracle.normal(size=2)
    else:
        expected = np.full(2, 7.0 if strategy == "constant" else 3.0)
    rng = np.random.default_rng(13)
    output, remaining, record = p.impute_observation(
        (spec,), values, mask, torch.tensor([0, 1, 2]), rng=rng
    )
    np.testing.assert_allclose(output[[1, 3], 0], expected, rtol=1e-14, atol=1e-14)
    assert record["fits"][0]["support_rows"] == [0, 2]
    assert record["original_missing_cells"] == 3
    assert record["remaining_missing_cells"] == 1
    assert bool(remaining[3, 1])
    assert bool(torch.isnan(output[3, 1]))
    assert not bool(remaining[:, 0].any())
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    changed = values.clone()
    changed[1, 0], changed[3, 0] = -1e30, 1e30
    second, _, second_record = p.impute_observation(
        (spec,), changed, mask, torch.tensor([0, 1, 2]), rng=np.random.default_rng(13)
    )
    torch.testing.assert_close(output, second, rtol=0, atol=0, equal_nan=True)
    assert second_record["fits"] == record["fits"]
    assert p.imputation_specs_from_dict(json.loads(json.dumps([asdict(spec)]))) == (spec,)


def test_empty_support_rejects_without_query_fallback_and_rolls_back() -> None:
    inputs = torch.tensor([[1.0, 1.0], [2.0, 2.0], [9.0, 9.0]], dtype=torch.float64)
    mask = torch.tensor([[False, True], [False, True], [True, False]])
    rng = np.random.default_rng(3)
    initial = snapshot_generator(rng)
    with pytest.raises(ValueError, match="no observed support"):
        p.impute_observation(
            (p.ImputationSpec(0, "gaussian"), p.ImputationSpec(1, "mean")),
            inputs,
            mask,
            torch.tensor([0, 1]),
            rng=rng,
        )
    assert snapshot_generator(rng) == initial
    output, remaining, record = p.impute_observation(
        (p.ImputationSpec(1, "constant", value=7.0),), inputs, mask, torch.tensor([0, 1]), rng=rng
    )
    torch.testing.assert_close(
        output[:2, 1], torch.tensor([7.0, 7.0], dtype=torch.float64), rtol=0, atol=0
    )
    assert record["fits"][0]["support_rows"] == []
    assert bool(remaining[2, 0])


def test_typed_sampling_and_constant_domains() -> None:
    inputs = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64)
    mask = torch.tensor([[False], [False], [True]])
    schema = (p.TrainingFeature("categorical", ("a", "b")),)
    for spec in (
        p.ImputationSpec(0, "sampled-support"),
        p.ImputationSpec(0, "constant", value=1.0),
    ):
        out, _, _ = p.impute_observation(
            (spec,), inputs, mask, torch.tensor([0, 1]), schema, rng=np.random.default_rng(0)
        )
        assert float(out[2, 0]) in (0.0, 1.0)
    for spec, message in (
        (p.ImputationSpec(0), "continuous"),
        (p.ImputationSpec(0, "constant", value=2.0), "typed feature"),
    ):
        with pytest.raises(ValueError, match=message):
            p.impute_observation(
                (spec,), inputs, mask, torch.tensor([0, 1]), schema, rng=np.random.default_rng(0)
            )


@pytest.mark.parametrize("targets", [False, True])
def test_observation_imputation_archive_request_resume(tmp_path: Path, targets: bool) -> None:
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0, 1), probability=0.3),
        moments=(p.SupportMomentSpec(0, clip_sigma=3.0),),
        target_noise=p.TargetNoisePlan("gaussian", scale=0.1) if targets else None,
        target_transform=p.TargetTransformPlan((p.MeasurementStage("tanh", (0,)),))
        if targets
        else None,
        imputations=(p.ImputationSpec(0, "gaussian"), p.ImputationSpec(1, "median")),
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
    assert task.missing_mask is not None
    assert not bool(task.missing_mask.any())
    assert bool(torch.isfinite(task.inputs).all())
    record = json.loads(task.recipe_json)
    receipt = record["observation"]
    assert receipt["version"] == "r0-missing-observation-v8"
    assert receipt["imputation"]["original_missing_cells"] > 0
    assert observation.matches(record, p.CausalLimits())
    assert not replace(observation, imputations=(p.ImputationSpec(0, "mean"),)).matches(
        record, p.CausalLimits()
    )
    original = p.restore_observation_source(task)
    expected = p.generate_task(request.recipe, seed=31, task_id=0)
    torch.testing.assert_close(original.inputs, expected.inputs, rtol=0, atol=0)
    torch.testing.assert_close(original.targets, expected.targets, rtol=0, atol=0)
    with pytest.raises(ValueError, match="observation values or mask"):
        replace(task, inputs=task.inputs + 1)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_imputation_resource_admission_preserves_rng() -> None:
    rng = np.random.default_rng(4)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="workspace"):
        p.impute_observation(
            (p.ImputationSpec(0, "gaussian"),),
            torch.ones((3, 1), dtype=torch.float64),
            torch.zeros((3, 1), dtype=torch.bool),
            torch.tensor([0]),
            rng=rng,
            limits=p.CausalLimits(working_bytes=1),
        )
    assert snapshot_generator(rng) == before
