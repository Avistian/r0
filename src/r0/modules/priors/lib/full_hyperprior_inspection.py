"""Inspect frozen replacement provenance and independently replay visible arrays."""

from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.full_hyperprior_output import (
    full_hyperprior_from_dict,
    generate_full_hyperprior,
)
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.training_task import TrainingTask


def full_hyperprior_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = population_task_record(task)
    recipe = full_hyperprior_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_full_hyperprior(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_population_task(task, expected, record)
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("full hyperprior observation provenance contains unsupported fields")
    for key, field in (("inputs", "inputs"), ("signal", "scores"), ("target", "targets")):
        add(
            key,
            key.title(),
            [],
            "fresh population under whole same-family replacements",
            getattr(expected, field)[list(indices)],
            {"selected_nodes": recipe.selected, "calibration_law": recipe.calibration_law},
        )
    return {
        "version": "generation-graph-v1",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "component": None,
        "component_count": 0,
        "signal_max_error": 0.0,
        "target_max_error": 0.0,
        "selected_nodes": recipe.selected,
        "whole_prior_resampled": True,
    }
