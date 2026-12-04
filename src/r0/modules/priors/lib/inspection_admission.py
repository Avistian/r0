"""Shared trace-record and bounded row-selection admission."""

import json
from collections.abc import Sequence
from typing import Any

from r0.modules.priors.lib.training_task import TrainingTask


def inspection_record(task: TrainingTask) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if "quality_retry" in record:
        raise ValueError("quality retry inspection requires the retained selected source record")
    return record


def validate_inspection_rows(task: TrainingTask, indices: Sequence[int], column_start: int) -> None:
    if not 1 <= len(indices) <= 16:
        raise ValueError("select 1..16 original rows")
    if any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices):
        raise ValueError("invalid original row index")
    if type(column_start) is not int or not 0 <= column_start <= 4095:
        raise ValueError("column_start must be 0..4095")
