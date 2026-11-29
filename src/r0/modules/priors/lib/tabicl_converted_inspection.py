"""Trace the scalar source and complete-table conversion as separate stages."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_converted_output import (
    generate_tabicl_converted_mlp,
    tabicl_converted_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_scalar_inspection import tabicl_scalar_steps
from r0.modules.priors.lib.tabicl_scalar_output import generate_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_converted_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("converted TabICL transport fields differ")
    recipe = tabicl_converted_mlp_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_converted_mlp(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_tabicl_task(task, expected, recipe.version)
    source = generate_tabicl_scalar_mlp(
        recipe.source, seed=record["seed"], task_id=record["task_id"]
    )

    def source_add(
        key: str,
        label: str,
        parents: list[str],
        formula: str,
        values: torch.Tensor,
        parameters: dict[str, Any],
    ) -> None:
        add("source-" + key, label, ["source-" + p for p in parents], formula, values, parameters)

    result = tabicl_scalar_steps(source, indices, source_add, limits=limits)
    rows = list(indices)
    add(
        "inputs",
        "Converted table features",
        ["source-inputs"],
        "categorical conversion; outliers; standardization; permutation/scaling/padding",
        expected.inputs[rows],
        {"options": asdict(recipe.conversion.options)},
    )
    add(
        "target",
        "Converted target",
        ["source-signal"],
        "complete-table outliers/standardization and retained source class assignment",
        expected.targets[rows],
        {
            "requested_classes": recipe.conversion.options.classes,
            "multiclass_type": recipe.conversion.options.multiclass_type,
            "raw_draw_roles": tuple(draw.role for draw in recipe.conversion.raw),
        },
    )
    result.update(
        kind="tabicl_converted_mlp",
        episode_id=task.episode_id,
        signal_max_error=float((expected.scores[rows] - task.scores[rows].cpu()).abs().max()),
        target_max_error=float((expected.targets[rows] - task.targets[rows].cpu()).abs().max()),
    )
    return result
