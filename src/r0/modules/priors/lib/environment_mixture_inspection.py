"""Verify environment choice custody before exposing bounded assembly diagnostics."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.environment_assembly import generate_environment_assembly
from r0.modules.priors.lib.environment_inspection import assembly_steps
from r0.modules.priors.lib.environment_mixture import (
    environment_mixture_from_dict,
    generate_environment_mixture,
    realize_environment_mixture,
)
from r0.modules.priors.lib.training_task import TrainingTask


def environment_mixture_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    recipe = environment_mixture_from_dict(record["recipe"], limits=limits or CausalLimits())
    seed, task_id = record["seed"], record["task_id"]
    expected = generate_environment_mixture(recipe, seed=seed, task_id=task_id)
    if (
        task.recipe_json != expected.recipe_json
        or task.mechanism_json != expected.mechanism_json
        or task.source_task_id != expected.source_task_id
        or task.episode_id != expected.episode_id
        or task.classes != expected.classes
        or task.feature_schema != expected.feature_schema
        or task.probabilities is not None
        or any(
            not torch.equal(getattr(task, key).cpu(), getattr(expected, key))
            for key in ("inputs", "targets", "scores", "context_indices", "query_indices")
        )
    ):
        raise ValueError("environment mixture record differs from replay")
    assembly, receipt = realize_environment_mixture(recipe, seed=seed, task_id=task_id)
    underlying = generate_environment_assembly(assembly, seed=seed, task_id=task_id)
    trace = assembly_steps(underlying, indices, add, limits=limits)
    trace["episode_id"] = task.episode_id
    trace["environment_mixture"] = receipt
    return trace
