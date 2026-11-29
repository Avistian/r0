"""Original-row probability leaves, reduction and class emission for headless inspection."""

import json
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.direct_forest_decoding import direct_forest_from_dict
from r0.modules.priors.lib.direct_forest_recipe import RealizedDirectForestRecipe
from r0.modules.priors.lib.probability_forest_output import validate_probability_forest_task
from r0.modules.priors.lib.probability_forest_recipe import probability_forest_from_dict
from r0.modules.priors.lib.recursive_forest_evaluation import inspect_recursive_forest
from r0.modules.priors.lib.training_task import TrainingTask


def probability_forest_trace(
    task: TrainingTask, indices: Sequence[int], *, limits: CausalLimits, column_start: int = 0
) -> dict[str, Any]:
    record, card = json.loads(task.recipe_json), json.loads(task.mechanism_json)
    recipe = probability_forest_from_dict(record["recipe"], limits=limits)
    validate_probability_forest_task(task)
    source = direct_forest_from_dict(card["structure"]["recipe"], limits=limits)
    assert isinstance(source, RealizedDirectForestRecipe)
    paths = inspect_recursive_forest(source.forest, task.inputs.numpy(), limits=limits)
    leaves = {tuple(key): values for key, values in card["leaf_draws"]["leaves"]}
    rows = list(indices)
    nodes: list[dict[str, Any]] = []

    def add(
        key: str, parents: list[str], formula: str, values: torch.Tensor, parameters: dict[str, Any]
    ):
        matrix = values.reshape(len(values), -1)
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
                "values": cast(Any, matrix[rows, start:stop]).tolist(),
                "parameters": parameters,
            }
        )

    add("inputs", [], "original mixed-feature population", task.inputs, {})
    for tree in range(recipe.structure.plan.estimators):
        values = np.asarray(
            [
                leaves[(0 if len(source.forest.forests) == 1 else row, tree, paths[row][tree][-1])]
                for row in range(len(task.inputs))
            ],
            dtype=np.float64,
        )
        add(
            f"probability-tree-{tree}",
            ["inputs"],
            "inclusive threshold traversal to retained probability leaf",
            torch.tensor(values),
            {
                "paths": [paths[row][tree] for row in rows],
                "row_ownership": recipe.structure.plan.lifecycle,
            },
        )
    assert task.probabilities is not None
    add(
        "probabilities",
        [f"probability-tree-{i}" for i in range(recipe.structure.plan.estimators)],
        recipe.reduction,
        task.probabilities,
        {
            "weights": recipe.weights or (1.0,) * recipe.structure.plan.estimators,
            "vocabulary": task.classes,
        },
    )
    add(
        "targets",
        ["probabilities"],
        recipe.emission,
        task.targets[:, None],
        {"tie_rule": "smallest-class-index", "vocabulary": task.classes},
    )
    return {
        "version": "generation-graph-v1",
        "episode_id": task.episode_id,
        "rows": rows,
        "component_count": 0,
        "nodes": nodes,
        "target_origin": "native-variable-v1",
    }
