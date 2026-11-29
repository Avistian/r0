"""Validate the outer source envelope before tracing its canonical population."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_population_inspection import tabicl_population_steps
from r0.modules.priors.lib.tabicl_population_output import generate_tabicl_population_network
from r0.modules.priors.lib.tabicl_scalar_decoding import tabicl_scalar_mlp_from_dict
from r0.modules.priors.lib.tabicl_scalar_output import generate_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_scalar_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("TabICL scalar transport fields differ")
    recipe = tabicl_scalar_mlp_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_scalar_mlp(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    inner = generate_tabicl_population_network(
        recipe.population, seed=record["seed"], task_id=record["task_id"]
    )
    result = tabicl_population_steps(inner, indices, add, limits=limits)
    result.update(
        kind="tabicl_subgroup_scalar_mlp",
        episode_id=task.episode_id,
        group_id=recipe.subgroup.group.group_id,
        subgroup_id=recipe.subgroup.subgroup_id,
    )
    return result
