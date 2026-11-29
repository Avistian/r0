"""Complete emitted-table comparison shared by TabICL source envelopes."""

import json

import torch

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.gp_task_validation import (
    validate_gp_execution as validate_execution_header,
)
from r0.modules.priors.lib.training_task import TrainingTask


def validate_tabicl_task(task: TrainingTask, expected: TrainingTask, version: str) -> None:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("TabICL population transport fields differ")
    expected_record = json.loads(expected.recipe_json)
    if any(
        not exact_frozen_equal(record[k], expected_record[k]) for k in ("recipe", "seed", "task_id")
    ) or not exact_frozen_equal(
        json.loads(task.mechanism_json), json.loads(expected.mechanism_json)
    ):
        raise ValueError("TabICL population metadata differs from replay")
    validate_execution_header(record["execution"], version)
    for name in (
        "source_task_id",
        "episode_id",
        "task_type",
        "classes",
        "feature_schema",
        "target_origin",
        "missing_mask",
        "observation_truth",
    ):
        if not exact_frozen_equal(getattr(task, name), getattr(expected, name)):
            raise ValueError("TabICL population task identity or schema differs")
    for name in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
    ):
        actual, wanted = getattr(task, name), getattr(expected, name)
        if actual is None or wanted is None:
            if actual is not wanted:
                raise ValueError("TabICL population probabilities differ")
        elif (
            actual.layout != wanted.layout
            or actual.dtype != wanted.dtype
            or actual.shape != wanted.shape
            or not torch.equal(actual.cpu(), wanted)
        ):
            raise ValueError("TabICL population tensors differ from original table replay")
