"""Standalone direct forest traces bind full emitted populations before row selection."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.direct_forest_recipe import RealizedDirectForestRecipe
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.recursive_forest_evaluation import inspect_recursive_forest
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.training_task import TrainingTask


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("direct forest duplicate JSON field")
        result[key] = value
    return result


def validate_direct_forest_task(task: TrainingTask, expected: TrainingTask) -> None:
    """The direct source owns its two-field execution header, not a GP envelope."""
    record = json.loads(task.recipe_json, object_pairs_hook=_unique)
    wanted = json.loads(expected.recipe_json, object_pairs_hook=_unique)
    if (
        not exact_frozen_equal(record, wanted)
        or encode(json.loads(task.mechanism_json, object_pairs_hook=_unique))
        != encode(json.loads(expected.mechanism_json, object_pairs_hook=_unique))
        or any(
            not exact_frozen_equal(getattr(task, name), getattr(expected, name))
            for name in (
                "source_task_id",
                "episode_id",
                "task_type",
                "classes",
                "feature_schema",
                "target_origin",
                "missing_mask",
                "observation_truth",
            )
        )
    ):
        raise ValueError("direct forest task metadata differs from complete replay")
    for name in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
    ):
        actual, value = getattr(task, name), getattr(expected, name)
        if actual is None or value is None:
            if actual is not value:
                raise ValueError("direct forest task probabilities differ from replay")
        elif (
            type(actual) is not torch.Tensor
            or actual.dtype != value.dtype
            or actual.shape != value.shape
            or actual.layout != value.layout
            or actual.device != value.device
            or actual.requires_grad != value.requires_grad
            or not torch.equal(actual, value)
        ):
            raise ValueError("direct forest task tensor differs from complete replay")


def explain_direct_forest(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generate import generate_task, recipe_from_dict

    if (
        not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or type(column_start) is not int
        or not 0 <= column_start <= 4095
    ):
        raise ValueError("direct forest requires bounded original rows and columns")
    if component is not None:
        raise ValueError("direct forest inspection requires the complete forest")
    record = json.loads(task.recipe_json, object_pairs_hook=_unique)
    cap = limits or CausalLimits()
    recipe = recipe_from_dict(record["recipe"], limits=cap)
    if not isinstance(recipe, RealizedDirectForestRecipe):
        raise ValueError("direct forest inspection requires its realized recipe")
    expected = generate_task(recipe, seed=record["seed"], task_id=record["task_id"])
    validate_direct_forest_task(task, expected)
    # The per-row lifecycle binds one forest to each original population row.
    # Do not slice inputs before validating and traversing that complete population.
    paths = inspect_recursive_forest(recipe.forest, task.inputs.numpy(), limits=cap)
    rows = list(indices)
    nodes: list[dict[str, Any]] = []

    def add(
        key: str, parents: list[str], formula: str, values: torch.Tensor, parameters: dict[str, Any]
    ) -> None:
        matrix = values.reshape(len(rows), -1)
        start = min(column_start, matrix.shape[1] - 1)
        stop = min(start + 32, matrix.shape[1])
        nodes.append(
            {
                "id": key,
                "label": key,
                "parents": parents,
                "formula": formula,
                "shape": list(matrix.shape),
                "column_indices": list(range(start, stop)),
                "values": [[float(v) for v in row] for row in matrix[:, start:stop]],
                "parameters": parameters,
            }
        )

    add(
        "inputs",
        [],
        "retained original feature population",
        task.inputs[rows],
        {"original_rows": rows},
    )
    owned = recipe.request.plan.lifecycle == "fresh-forest-per-row"
    members: list[str] = []
    for member in range(recipe.request.plan.estimators):
        forest_indices = [row if owned else 0 for row in rows]
        trees = [recipe.forest.forests[index].trees[member] for index in forest_indices]
        routes = [paths[row][member] for row in rows]
        leaves = [tree.nodes[route[-1]] for tree, route in zip(trees, routes, strict=True)]
        values = (
            [[leaf.label] for leaf in leaves]
            if recipe.request.plan.classes
            else [leaf.value for leaf in leaves]
        )
        key = f"direct-tree-{member}"
        members.append(key)
        add(
            key,
            ["inputs"],
            "feature <= threshold goes left; otherwise right",
            torch.tensor(values, dtype=task.inputs.dtype),
            {
                "original_rows": rows,
                "forest_indices": forest_indices,
                "paths": [list(path) for path in routes],
                "path_nodes": [
                    [asdict(tree.nodes[i]) for i in path]
                    for tree, path in zip(trees, routes, strict=True)
                ],
            },
        )
    add(
        "target",
        members,
        "declared majority/tie law or FP32 mean of scaled leaf values"
        if recipe.request.plan.fp32
        else "declared majority/tie law or compensated mean of scaled leaf values",
        task.targets[rows],
        {
            "task": recipe.request.plan.task,
            "tie_break": recipe.request.plan.tie_break,
            "classes": list(task.classes),
            "lifecycle": recipe.request.plan.lifecycle,
        },
    )
    context = {int(i) for i in task.context_indices}
    add(
        "split",
        ["inputs", "target"],
        "0=context, 1=query",
        torch.tensor([int(i not in context) for i in rows]),
        {"original_rows": rows},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "direct_forest",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 1,
        "nodes": nodes,
        "signal_max_error": 0.0,
        "target_max_error": 0.0,
    }
