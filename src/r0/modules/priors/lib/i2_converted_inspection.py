"""Typed I2 source inspection delegates only after complete outer custody checks."""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_inspection import converted_steps
from r0.modules.priors.lib.converted_output import generate_converted
from r0.modules.priors.lib.i2_converted_output import generate_i2_converted, i2_converted_from_dict
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def i2_converted_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("typed I2 transport fields differ")
    recipe = i2_converted_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_i2_converted(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    assert recipe.graph is not None
    inner = generate_converted(recipe.graph.recipe, seed=recipe.seed, task_id=recipe.task_id)
    report = converted_steps(
        replace(inner, episode_id=task.episode_id), indices, add, limits=limits
    )
    return {
        **report,
        "kind": "i2_converted_geometry",
        "proposal_count": len(recipe.proposals.proposals),
    }
