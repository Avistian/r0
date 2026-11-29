"""Restore source buffers after the complete observation replay has been validated."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING

from r0.modules.priors.lib.observation_source_schema import (
    observation_source_schema as _source_schema,
)
from r0.modules.priors.lib.observation_target_stages import original_target_origin
from r0.modules.priors.lib.representatives import encode

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def restore_observation_buffers(task: "TrainingTask") -> "TrainingTask":
    """Restore retained source buffers for separate structural replay/inspection."""
    truth = task.observation_truth
    assert truth is not None
    record = json.loads(truth.record_json)
    if record.get("version") == "r0-observation-sequence-v1":
        from r0.modules.priors.lib.observation_sequence_output import restore_sequence_buffers

        return restore_sequence_buffers(task)
    source = json.loads(task.recipe_json)
    source.pop("observation")
    return replace(
        task,
        inputs=truth.raw_inputs.clone(),
        targets=truth.source_targets.clone() if truth.source_targets is not None else task.targets,
        probabilities=truth.source_probabilities
        if any(stage in record for stage in ("target_noise", "target_transform", "confounding"))
        else task.probabilities,
        target_origin=original_target_origin(record, task.target_origin),
        feature_schema=_source_schema(record) if "encoding" in record else task.feature_schema,
        missing_mask=None,
        observation_truth=None,
        source_task_id=record["source_task_id"],
        episode_id=record["episode_id"],
        recipe_json=encode(source),
    )


def restore_observation_source(task: "TrainingTask") -> "TrainingTask":
    """Restore retained source buffers after verifying all observation stages."""
    from r0.modules.priors.lib.missing_observation import validate_missing_observation

    validate_missing_observation(task)
    return restore_observation_buffers(task)
