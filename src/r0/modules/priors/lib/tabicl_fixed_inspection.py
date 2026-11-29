"""Validate logical-address custody before inspecting the converted table."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_converted_inspection import tabicl_converted_steps
from r0.modules.priors.lib.tabicl_converted_output import generate_tabicl_converted_mlp
from r0.modules.priors.lib.tabicl_fixed_output import (
    generate_tabicl_addressed_mlp,
    tabicl_addressed_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_addressed_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("addressed MLP transport fields differ")
    recipe = tabicl_addressed_mlp_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_addressed_mlp(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    inner = generate_tabicl_converted_mlp(
        recipe.recipe, seed=record["seed"], task_id=record["task_id"]
    )
    result = tabicl_converted_steps(inner, indices, add, limits=limits)
    result.update(
        kind="tabicl_addressed_mlp",
        episode_id=task.episode_id,
        logical_coordinates=recipe.address.coordinates,
        group_id=recipe.address.group_id,
    )
    return result
