"""Inspect retained attempts with explicit output-to-original-row correspondence."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_addressed_source_output import generate_source_inner
from r0.modules.priors.lib.tabicl_causal_inspection import tabicl_causal_mlp_steps
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_converted_inspection import tabicl_converted_steps
from r0.modules.priors.lib.tabicl_retry_addressing import retry_mechanism_address
from r0.modules.priors.lib.tabicl_retry_decoding import tabicl_retried_source_from_dict
from r0.modules.priors.lib.tabicl_retry_output import generate_tabicl_retried_source
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.tabicl_subgroup_tree_inspection import tabicl_subgroup_tree_steps
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_retried_source_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("retried source transport fields differ")
    recipe = tabicl_retried_source_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_tabicl_retried_source(
        recipe, seed=record["seed"], task_id=record["task_id"]
    )
    validate_tabicl_task(task, expected, recipe.version)
    rows = list(indices)
    if not rows or any(type(row) is not int or not 0 <= row < recipe.shape.rows for row in rows):
        raise ValueError("retry inspection requires valid output row indices")
    index = len(recipe.attempts) - 1
    selected = recipe.attempts[index]
    post = selected.postprocess
    raw_rows = [post.row_permutation[row] for row in rows]
    address = retry_mechanism_address(recipe.address, index)
    raw = generate_source_inner(selected.inner, seed=address.episode_seed, task_id=recipe.task_id)
    observations: dict[str, torch.Tensor] = {}

    def raw_add(
        key: str,
        label: str,
        parents: list[str],
        formula: str,
        values: torch.Tensor,
        parameters: dict[str, Any],
    ) -> None:
        if key in ("inputs", "target"):
            observations[key] = values
        add(
            "raw-" + key,
            label,
            ["raw-" + parent for parent in parents],
            formula,
            values,
            parameters,
        )

    inspect = (
        tabicl_subgroup_tree_steps
        if isinstance(selected.inner, TabICLSubgroupTree)
        else tabicl_causal_mlp_steps
        if isinstance(selected.inner, TabICLCausalMLP)
        else tabicl_converted_steps
    )
    result = inspect(raw, raw_rows, raw_add, limits=limits)
    converted = observations["inputs"]
    actual_inputs = torch.zeros_like(converted)
    actual_inputs[:, : post.active_features] = converted[:, list(post.selected_columns)]
    actual_targets = observations["target"]
    if not torch.equal(actual_inputs, expected.inputs[rows]) or not torch.equal(
        actual_targets, expected.targets[rows]
    ):
        raise ValueError("retry inspection postprocessing differs from emitted values")
    add(
        "postprocess",
        "Retained feature selection and row repair",
        ["raw-inputs", "raw-target"],
        "map output rows to original rows; keep ordered nonconstant columns; zero-pad",
        actual_inputs,
        {
            "output_rows": rows,
            "raw_rows": raw_rows,
            "selected_columns": post.selected_columns,
            "active_features": post.active_features,
            "split_repair_attempts": len(post.attempted_permutations),
            "postprocess_valid": post.valid,
            "postprocess_reason": post.reason,
            "filter_reason": selected.filter_record.reason
            if selected.filter_record is not None
            else "ineligible",
            "selected_attempt": index,
            "accepted": recipe.accepted,
            "exhausted": recipe.exhausted,
        },
    )
    add(
        "inputs",
        "Emitted features",
        ["postprocess"],
        "postprocessed feature columns",
        actual_inputs,
        {"active_features": post.active_features},
    )
    add(
        "target",
        "Emitted targets",
        ["raw-target", "postprocess"],
        "same retained row mapping as features; target values unchanged",
        actual_targets,
        {"output_rows": rows, "raw_rows": raw_rows},
    )
    result.update(
        kind="tabicl_retried_source",
        episode_id=task.episode_id,
        rows=rows,
        raw_rows=raw_rows,
        selected_attempt=index,
        attempt_count=len(recipe.attempts),
        accepted=recipe.accepted,
        exhausted=recipe.exhausted,
        signal_max_error=float((raw.scores[raw_rows] - task.scores[rows].cpu()).abs().max()),
        target_max_error=float((actual_targets - task.targets[rows].cpu()).abs().max()),
    )
    return result
