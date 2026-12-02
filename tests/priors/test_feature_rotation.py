"""Cyclic column movement preserves typed learner features and missing-value custody."""

from dataclasses import replace
from pathlib import Path

import torch

from r0.modules import priors as p


def test_literal_cyclic_shift_moves_schema_and_mask_without_changing_labels():
    base = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=3, signal_features=3, active_features=3),
        seed=3,
        task_id=4,
    )
    values = torch.tensor([[10.0, 0.0, 30.0]] * 16, dtype=torch.float64)
    schema = (
        p.TrainingFeature(),
        p.TrainingFeature("categorical", ("no", "yes")),
        p.TrainingFeature(),
    )
    base = replace(base, inputs=values, feature_schema=schema)
    masked = p.MaskObservationStage(p.MissingnessPlan("mcar", (1,), probability=1.0))
    sequence = p.ObservationSequence(
        (masked, p.FeatureRotationObservationStage(p.FeatureRotationPlan(1)))
    )
    task = p.observe_sequence(base, sequence, seed=7)
    assert torch.equal(task.inputs[:, 0], values[:, 2])
    assert torch.equal(task.inputs[:, 1], values[:, 0])
    assert torch.isnan(task.inputs[:, 2]).all()
    assert task.feature_schema == (schema[2], schema[0], schema[1])
    assert task.missing_mask is not None
    assert task.missing_mask[:, 2].all()
    assert not task.missing_mask[:, :2].any()
    assert torch.equal(task.targets, base.targets)
    assert torch.equal(task.context_indices, base.context_indices)
    p.validate_observation_sequence(task)


def test_random_shift_uses_uniform_index_draw_and_ignores_values():
    import json

    import numpy as np

    base = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=3, signal_features=3, active_features=3),
        seed=3,
        task_id=4,
    )
    sequence = p.ObservationSequence((p.FeatureRotationObservationStage(p.FeatureRotationPlan()),))
    task = p.observe_sequence(base, sequence, seed=7)
    # Independent specified PCG64 stage coordinate construction.
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([0x4F425351, 1, 4, 7, 0, 3, 0, 4, 0, 0, 0]))
    )
    shift = int(rng.integers(3))
    assert torch.equal(task.inputs, torch.roll(base.inputs, shift, dims=1))
    changed = p.observe_sequence(
        replace(base, inputs=base.inputs * 999, targets=base.targets + 999), sequence, seed=7
    )
    assert task.observation_truth is not None
    assert changed.observation_truth is not None
    before = json.loads(task.observation_truth.record_json)["stages"][0]
    after = json.loads(changed.observation_truth.record_json)["stages"][0]
    assert before["fit"] == after["fit"]
    assert before["final"] == after["final"]


def test_rotation_saved_online_resume_and_tamper(tmp_path: Path):
    import json

    import pytest

    from r0.modules import generation as g

    recipe = p.LinearRecipe(
        rows=16, context_rows=8, features=3, signal_features=3, active_features=3
    )
    sequence = p.ObservationSequence((p.FeatureRotationObservationStage(p.FeatureRotationPlan(2)),))
    request = g.RunRequest(
        recipe,
        seed=3,
        count=2,
        max_seconds=30,
        max_bytes=8_000_000,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=7),
    )
    assert g.run_generation(request, tmp_path).completed == 2
    with g.OnlineDatasetStream(request, workers=1) as stream:
        for path in sorted(tmp_path.rglob("data-*.zip")):
            for saved in g.load_group(path):
                item = next(stream)
                assert torch.equal(saved.inputs, item.task.inputs)
                assert saved.recipe_json == item.task.recipe_json
                p.validate_observation_sequence(saved)
                assert saved.observation_truth is not None
                record = json.loads(saved.observation_truth.record_json)
                record["stages"][0]["fit"]["shift"] = 0
                with pytest.raises(ValueError, match="receipts, order or identity"):
                    p.validate_observation_sequence(
                        replace(
                            saved,
                            observation_truth=replace(
                                saved.observation_truth, record_json=json.dumps(record)
                            ),
                        )
                    )
                stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0
