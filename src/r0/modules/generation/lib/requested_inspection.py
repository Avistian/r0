"""Authenticate per-task network transport before inspecting normalized source replay."""

import json
from collections.abc import Sequence
from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

import torch

from r0.modules import priors as p
from r0.modules.generation.lib.ordered_observation_request import OrderedObservationRequest
from r0.modules.generation.lib.requests import RunRequest, record_matches
from r0.modules.generation.lib.task_construction import task_construction_source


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
) -> dict[str, Any]:
    """Inspect an ordered-observed per-task network under its exact creation request.

    This bounded adapter authenticates the request and all source/observed buffers
    before omitting the construction receipt from an inspection-only replay copy.
    Caller archives and identities are unchanged. Quality-retry wrappers use
    their retained source/filter diagnostic adapter.
    Other construction families and outer mixture wrappers remain unsupported.
    """
    if type(request) is not RunRequest or type(task) is not p.TrainingTask:
        raise ValueError("request inspection requires exact request and task types")
    if "quality_retry" in json.loads(task.recipe_json):
        from r0.modules.generation.lib.quality_requested_inspection import (
            explain_quality_requested_task,
        )

        return explain_quality_requested_task(request, task, indices, column_start=column_start)
    if request.construction is None or type(request.observation) is not OrderedObservationRequest:
        raise ValueError("request inspection requires per-task network and ordered observations")
    source_controls = task_construction_source(request.construction)
    if source_controls.get("topology") != "network":
        raise ValueError("request inspection currently supports per-task network construction")
    if (
        not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or type(column_start) is not int
        or not 0 <= column_start <= 4095
    ):
        raise ValueError("request inspection requires bounded original rows and columns")
    record = json.loads(task.recipe_json)
    if set(record) != {
        "recipe",
        "seed",
        "task_id",
        "execution",
        "construction_sampling",
        "observation",
    }:
        raise ValueError("request inspection transport fields differ")
    if (
        type(record["task_id"]) is not int
        or type(record["seed"]) is not int
        or not record_matches(record, request, record["task_id"])
    ):
        raise ValueError("request inspection construction or observation binding differs")
    limits = request.causal_limits or p.CausalLimits()
    source = request.observation.validate(task, limits)
    source_record = json.loads(source.recipe_json)
    receipt = source_record.pop("construction_sampling")
    normalized_source = replace(source, recipe_json=json.dumps(source_record, sort_keys=True))
    recipe = p.recipe_from_dict(source_record["recipe"], limits=limits)
    if type(recipe) is not p.NetworkRecipe:
        raise ValueError("request inspection requires a frozen standalone network")
    expected_source = p.generate_task(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_requested_replay(normalized_source, expected_source, observed=False)
    normalized = request.observation.apply(expected_source, limits)
    validate_requested_replay(task, normalized, observed=True)
    trace = p.explain_generation(normalized, indices, column_start=column_start, limits=limits)
    return {
        **trace,
        "episode_id": task.episode_id,
        "request_binding": {
            "construction_sampling": receipt,
            "source_task_id": task.source_task_id,
            "normalized_episode_id": normalized.episode_id,
            "qualification": (
                "Exact request and complete replay validated; normalized inspection copy only"
            ),
        },
    }
