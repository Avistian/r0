"""Semantic policy-task replay and original-row surgical traces."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_policy_decoding import gp_policy_from_dict
from r0.modules.priors.lib.gp_policy_output import generate_gp_policy
from r0.modules.priors.lib.gp_root_intervention_inspection import gp_intervention_steps
from r0.modules.priors.lib.gp_root_intervention_output import generate_gp_root_intervention
from r0.modules.priors.lib.gp_root_task_validation import gp_root_task_record
from r0.modules.priors.lib.gp_task_validation import validate_gp_task
from r0.modules.priors.lib.training_task import TrainingTask


def validate_gp_policy_task(task: TrainingTask, *, limits: CausalLimits):
    record = gp_root_task_record(task)
    recipe = gp_policy_from_dict(record["recipe"], limits=limits)
    expected = generate_gp_policy(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_gp_task(task, expected, recipe.version)
    return recipe


def gp_policy_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    cap = limits or CausalLimits()
    recipe = validate_gp_policy_task(task, limits=cap)
    record = json.loads(task.recipe_json)
    underlying = generate_gp_root_intervention(
        recipe.runtime, seed=record["seed"], task_id=record["task_id"]
    )
    trace = gp_intervention_steps(underlying, indices, add, limits=cap)
    return {
        **trace,
        "kind": "sampled_gp_policy",
        "episode_id": task.episode_id,
        "sampled_policy": json.loads(task.mechanism_json),
        "raw_policy_draws": len(recipe.raw),
    }
