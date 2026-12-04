"""Literal projection preserves full original truth and current relabeled targets."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def source():
    return p.generate_task(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=3,
            signal_features=3,
            active_features=3,
            task_type="binary",
            classes=2,
        ),
        seed=202,
        task_id=4,
    )


def sequence(columns: tuple[int, ...] = (2, 0), probability: float = 0.0):
    return p.ObservationSequence(
        (
            p.TargetNoiseObservationStage(p.TargetNoisePlan("symmetric-flip", probability=1)),
            p.MaskObservationStage(p.MissingnessPlan("mcar", (0, 1, 2), probability=probability)),
            p.ColumnProjectionObservationStage(p.ColumnProjectionPlan(columns)),
        )
    )


def test_literal_projection_buffers_posteriors_and_archive(tmp_path: Path):
    raw = source()
    task = p.observe_sequence(raw, sequence(), seed=7)
    assert torch.equal(task.inputs, raw.inputs[:, [2, 0]])
    assert torch.equal(task.targets, 1 - raw.targets)
    assert task.probabilities is None
    assert task.observation_truth is not None
    assert torch.equal(task.observation_truth.raw_inputs, raw.inputs)
    assert task.observation_truth.source_probabilities is not None
    assert raw.probabilities is not None
    assert torch.equal(task.observation_truth.source_probabilities, raw.probabilities)
    restored = p.restore_observation_source(task)
    assert restored.recipe_json == raw.recipe_json
    assert torch.equal(restored.inputs, raw.inputs)
    assert torch.equal(restored.targets, raw.targets)
    path = tmp_path / "projected.zip"
    g.save_group(path, [(4, task)], max_bytes=8 * 1024**2)
    loaded = next(g.load_group(path))
    assert loaded.recipe_json == task.recipe_json
    assert torch.equal(loaded.inputs, task.inputs)
    assert loaded.observation_truth is not None
    assert loaded.observation_truth.raw_inputs.shape == (16, 3)
    p.validate_observation_sequence(loaded)
    graph = p.explain_generation(loaded, (0, 1))
    assert graph["nodes"][-1]["parameters"]["projection"]["columns"] == [2, 0]
    with pytest.raises(ValueError, match="output tensors or schema"):
        replace(task, inputs=task.inputs.flip(1))
    with pytest.raises(ValueError, match="source buffers or metadata"):
        replace(task, observation_truth=replace(task.observation_truth, raw_inputs=raw.inputs + 1))


def test_mask_and_probability_projection_and_permutation():
    raw = source()
    full = p.observe_sequence(raw, sequence((0, 1, 2), probability=0.5), seed=7)
    narrow = p.observe_sequence(raw, sequence((2, 0), probability=0.5), seed=7)
    assert full.observation_truth is not None
    assert narrow.observation_truth is not None
    assert full.missing_mask is not None
    assert narrow.missing_mask is not None
    assert torch.equal(narrow.missing_mask, full.missing_mask[:, [2, 0]])
    assert torch.equal(
        narrow.observation_truth.probabilities, full.observation_truth.probabilities[:, [2, 0]]
    )
    permuted = p.observe_sequence(raw, sequence((2, 0, 1)), seed=7)
    assert permuted.probabilities is None
    assert torch.equal(permuted.inputs, raw.inputs[:, [2, 0, 1]])


def test_strict_controls_order_and_raw_workspace():
    for columns in ((), (0, 0), (False,), (256,)):
        with pytest.raises(ValueError, match="bounded unique"):
            p.ColumnProjectionPlan(columns)
    with pytest.raises(ValueError, match="current observation width"):
        p.observe_sequence(source(), sequence((3,)), seed=7)
    with pytest.raises(ValueError, match="terminal"):
        p.ObservationSequence(
            (
                p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((0,))),
                p.TargetNoiseObservationStage(p.TargetNoisePlan("symmetric-flip")),
            )
        )
    task = p.observe_sequence(source(), sequence((0,)), seed=7)
    encoded = p.observation_sequence_record(sequence((0,)))
    assert p.observation_sequence_from_dict(encoded) == sequence((0,))
    encoded["stages"][-1]["controls"]["plan"]["extra"] = 1
    with pytest.raises(ValueError, match="fields"):
        p.observation_sequence_from_dict(encoded)
    assert task.observation_truth is not None
    assert json.loads(task.observation_truth.record_json)["stages"][-1]["fit"]["source_width"] == 3


def test_original_width_controls_workspace_before_projection():
    controls = sequence((0,))
    limited = replace(controls, limits=replace(controls.limits, working_bytes=180000))
    with pytest.raises(ValueError, match="workspace limit"):
        p.observe_sequence(source(), limited, seed=7)
