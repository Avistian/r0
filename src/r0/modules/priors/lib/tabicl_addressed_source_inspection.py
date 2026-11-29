"""Dynamic shape/address validation before source-family inspection."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_addressed_source_output import (
    generate_source_inner,
    generate_tabicl_addressed_source,
    tabicl_addressed_source_from_dict,
)
from r0.modules.priors.lib.tabicl_causal_inspection import tabicl_causal_mlp_steps
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_converted_inspection import tabicl_converted_steps
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.tabicl_subgroup_tree_inspection import tabicl_subgroup_tree_steps
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_addressed_source_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("addressed source transport fields differ")
    recipe = tabicl_addressed_source_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_addressed_source(
        recipe, seed=record["seed"], task_id=record["task_id"]
    )
    validate_tabicl_task(task, expected, recipe.version)
    inner = generate_source_inner(recipe.inner, seed=record["seed"], task_id=record["task_id"])
    inspect = (
        tabicl_subgroup_tree_steps
        if isinstance(recipe.inner, TabICLSubgroupTree)
        else tabicl_causal_mlp_steps
        if isinstance(recipe.inner, TabICLCausalMLP)
        else tabicl_converted_steps
    )
    result = inspect(inner, indices, add, limits=limits)
    result.update(
        kind="tabicl_addressed_source",
        episode_id=task.episode_id,
        logical_coordinates=recipe.address.coordinates,
        group_id=recipe.address.group_id,
        mechanism=recipe.mechanism,
        shape={
            "rows": recipe.shape.rows,
            "context_rows": recipe.shape.context_rows,
            "features": recipe.shape.features,
            "max_features": recipe.shape.max_features,
        },
    )
    return result
