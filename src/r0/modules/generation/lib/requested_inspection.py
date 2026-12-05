"""Authenticate request transport before inspecting normalized source replay."""

import json
from collections.abc import Sequence
from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

import torch

from r0.modules import priors as p
from r0.modules.generation.lib.requests import RunRequest, record_matches


def _equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, torch.Tensor) or isinstance(expected, torch.Tensor):
        return (
            type(actual) is torch.Tensor
            and type(expected) is torch.Tensor
            and actual.dtype == expected.dtype
            and actual.device == expected.device
            and actual.requires_grad == expected.requires_grad
            and actual.layout == expected.layout
            and actual.shape == expected.shape
            and bool(
                torch.all((actual == expected) | (torch.isnan(actual) & torch.isnan(expected)))
            )
        )
    if type(actual) is not type(expected):
        return False
    if is_dataclass(actual) and not isinstance(actual, type):
        return all(
            _equal(getattr(actual, f.name), getattr(expected, f.name)) for f in fields(actual)
        )
    if isinstance(actual, (tuple, list)):
        left = cast(Sequence[Any], actual)
        return len(left) == len(expected) and all(
            _equal(a, b) for a, b in zip(left, expected, strict=True)
        )
    return actual == expected


def validate_requested_replay(
    actual: p.TrainingTask, expected: p.TrainingTask, *, observed: bool
) -> None:
    for field in fields(actual):
        name = field.name
        if observed and name in ("source_task_id", "episode_id", "recipe_json"):
            continue  # These bind the original receipt-bearing observation, validated first.
        left, right = getattr(actual, name), getattr(expected, name)
        if name == "observation_truth" and observed:
            if left is None or right is None:
                raise ValueError("request inspection requires both observation truths")
            for part in fields(left):
                if part.name != "record_json" and not _equal(
                    getattr(left, part.name), getattr(right, part.name)
                ):
                    raise ValueError("request inspection observation truth differs from replay")
        elif name in ("recipe_json", "mechanism_json"):
            if json.dumps(json.loads(left), sort_keys=True, allow_nan=False) != json.dumps(
                json.loads(right), sort_keys=True, allow_nan=False
            ):
                raise ValueError("request inspection source metadata differs from replay")
        elif not _equal(left, right):
            raise ValueError(f"request inspection {name} differs from replay")


def explain_requested_task(
    request: RunRequest,
    task: p.TrainingTask,
    indices: Sequence[int],
    *,
    column_start: int = 0,
    component: int | None = None,
) -> dict[str, Any]:
    """Inspect observations under the exact creation request and frozen source replay.

    Authenticate transport before normalizing an inspection-only copy; preserve
    every original archive, observation, identity and source/observed tensor check.
    """
    if type(request) is not RunRequest or type(task) is not p.TrainingTask:
        raise ValueError("request inspection requires exact request and task types")
    from r0.modules.generation.lib.categorical_source import (
        is_categorical_request,
        select_categorical_request,
    )
    from r0.modules.generation.lib.dataset_family import (
        dataset_family_source_task,
        is_dataset_family,
        select_dataset_family,
    )
    from r0.modules.priors.lib.outer_selection import unwrap_source_selection

    if is_categorical_request(request):
        record = json.loads(task.recipe_json)
        if not record_matches(record, request, record["task_id"]):
            raise ValueError("mixture inspection request binding differs")
        effective, _ = select_categorical_request(request, record["task_id"])
        return explain_requested_task(
            effective,
            unwrap_source_selection(task),
            indices,
            column_start=column_start,
            component=component,
        )
    if is_dataset_family(request):
        record = json.loads(task.recipe_json)
        if not record_matches(record, request, record["task_id"]):
            raise ValueError("family inspection request differs from the saved family")
        source = dataset_family_source_task(task, limits=request.causal_limits)
        effective, _ = select_dataset_family(request, record["task_id"])
        if effective.observation is not None:
            return explain_requested_task(
                effective, source, indices, column_start=column_start, component=component
            )
        return p.explain_generation(
            source,
            indices,
            column_start=column_start,
            component=component,
            limits=request.causal_limits,
        )
    if "quality_retry" in json.loads(task.recipe_json):
        from r0.modules.generation.lib.quality_requested_inspection import (
            explain_quality_requested_task,
        )

        return explain_quality_requested_task(request, task, indices, column_start=column_start)
    if request.observation is None:
        raise ValueError("request inspection requires an observation request")
    if (
        not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or type(column_start) is not int
        or not 0 <= column_start <= 4095
    ):
        raise ValueError("request inspection requires bounded original rows and columns")
    record = json.loads(task.recipe_json)
    if (
        type(record["task_id"]) is not int
        or type(record["seed"]) is not int
        or not record_matches(record, request, record["task_id"])
    ):
        raise ValueError("request inspection construction or observation binding differs")
    limits = request.causal_limits or p.CausalLimits()
    source = request.observation.validate(task, limits)
    source_record = json.loads(source.recipe_json)
    recipe = p.recipe_from_dict(source_record["recipe"], limits=limits)
    expected_source = p.generate_task(recipe, seed=record["seed"], task_id=record["task_id"])
    expected_record = json.loads(expected_source.recipe_json)
    transport = set(source_record) - set(expected_record)
    if transport - {"sampling", "construction", "construction_sampling"}:
        raise ValueError("request inspection source transport fields differ")
    # The complete request was authenticated above. Only its transport receipts
    # are removed from the inspection copy; all source tensors and metadata replay.
    normalized_source = replace(
        source,
        recipe_json=json.dumps(
            {k: v for k, v in source_record.items() if k not in transport}, sort_keys=True
        ),
    )
    validate_requested_replay(normalized_source, expected_source, observed=False)
    normalized = request.observation.apply(expected_source, limits)
    validate_requested_replay(task, normalized, observed=True)
    trace = p.explain_generation(
        normalized, indices, column_start=column_start, component=component, limits=limits
    )
    return {
        **trace,
        "episode_id": task.episode_id,
        "request_binding": {
            "construction_sampling": record.get("construction_sampling"),
            "transport_fields": sorted(transport),
            "source_task_id": task.source_task_id,
            "normalized_episode_id": normalized.episode_id,
            "qualification": (
                "Exact request and complete replay validated; normalized inspection copy only"
            ),
        },
    }
