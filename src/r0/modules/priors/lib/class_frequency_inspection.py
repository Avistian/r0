"""Headless scalar-source and frozen class-frequency conversion evidence."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.class_frequency_task import validate_class_frequency_task
from r0.modules.priors.lib.training_task import TrainingTask


def class_frequency_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    recipe = validate_class_frequency_task(task, limits=limits or CausalLimits())
    card = json.loads(task.mechanism_json)
    rows = list(indices)
    add("observed", "Inputs", [], "retained regression-source inputs", task.inputs[rows], {})
    values = torch.tensor(card["regression_targets"], dtype=torch.float64)
    add(
        "regression-target",
        "Original regression targets",
        [],
        "before class conversion",
        values[rows, None],
        {},
    )
    add(
        "target",
        "Class-frequency labels",
        ["regression-target"],
        (
            "frozen support order-statistic thresholds; ties to upper class"
            if card["frequency_fit"]["version"] == "dirichlet-support-rank-class-fit-r0-v1"
            else "frozen quantile thresholds; ties to upper class"
        ),
        task.targets[rows, None],
        {
            "thresholds": card["frequency_fit"]["thresholds"],
            "sampled_masses": card["frequency_fit"]["probabilities"],
            "fit_population": recipe.population,
            "fit_indices": card["fit_indices"],
        },
    )
    return {
        "version": "generation-graph-v1",
        "family": "class-frequency",
        "recipe_version": recipe.version,
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
    }
