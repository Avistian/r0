"""Validate complete policy tasks before delegating retained runtime traces."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.population_policy_output import (
    generate_population_policy,
    population_policy_from_dict,
)
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.training_task import TrainingTask


def validate_population_policy_task(task: TrainingTask, *, limits: CausalLimits):
    record = population_task_record(task)
    recipe = population_policy_from_dict(record["recipe"], limits=limits)
    expected = generate_population_policy(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, expected, record)
    return recipe


def population_policy_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generate import generate_task
    from r0.modules.priors.lib.population_inspection_dispatch import population_inspection_steps

    cap = limits or CausalLimits()
    recipe = validate_population_policy_task(task, limits=cap)
    underlying = generate_task(
        recipe.runtime, seed=recipe.original.seed, task_id=recipe.original.task_id
    )
    trace = population_inspection_steps(underlying, indices, add, limits=cap)
    return {
        **trace,
        "kind": "sampled_row_population_policy",
        "episode_id": task.episode_id,
        "sampled_policy": json.loads(task.mechanism_json),
        "raw_policy_draws": len(recipe.raw),
    }
