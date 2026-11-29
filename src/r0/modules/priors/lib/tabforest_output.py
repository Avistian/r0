"""Emit source-shaped batch tasks with native categorical feature and target codes."""

from dataclasses import asdict

import torch

from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_tree
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabforest_realization import (
    RealizedTabForestRecipe,
    realize_tabforest,
    tabforest_inputs,
)
from r0.modules.priors.lib.tabforest_recipe import TabForestRecipe, tabforest_stream
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


def generate_tabforest(
    recipe: TabForestRecipe | RealizedTabForestRecipe,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
) -> TrainingTask:
    if device != "cpu":
        raise ValueError("TabForest batch generation requires CPU")
    tabforest_stream(seed, task_id, "identity-check")
    if isinstance(recipe, RealizedTabForestRecipe):
        if (recipe.seed, recipe.task_id) != (seed, task_id):
            raise ValueError(
                "realized TabForest identity cannot change; use its request for a new task"
            )
        realized = recipe
        realized.__post_init__()
    else:
        realized = realize_tabforest(recipe, seed=seed, task_id=task_id)
    request = realized.request
    inputs = tabforest_inputs(realized)
    schema = [TrainingFeature() for _ in range(realized.shape.features)]
    for column, mapping in zip(realized.columns, realized.feature_maps, strict=True):
        inputs[:, column] = mapping.apply(inputs[:, column])
        schema[column] = TrainingFeature(
            "categorical", tuple(str(i) for i in range(len(mapping.cuts)))
        )
    x = torch.tensor(inputs, dtype=torch.float64)
    scores = evaluate_fitted_tree(realized.fit.function, x)
    targets = torch.tensor(realized.target_map.apply(scores.numpy()[:, 0]), dtype=torch.int64)
    config = asdict(realized)
    source_config = asdict(realized)
    source_config["request"] = {
        k: v for k, v in source_config["request"].items() if k not in ("context_rows", "split")
    }
    source_id = record_fingerprint((source_config, seed, task_id))
    permutation = torch.tensor(
        tabforest_stream(seed, task_id, f"split-{request.split}").permutation(request.rows)
    )
    return TrainingTask(
        source_id,
        record_fingerprint((source_id, request.split, request.context_rows)),
        "binary" if realized.shape.classes == 2 else "multiclass",
        encode(
            {
                "recipe": config,
                "seed": seed,
                "task_id": task_id,
                "execution": {"implementation": realized.version, "device": "cpu"},
            }
        ),
        encode(
            {
                "family": "tabforest",
                "lifecycle": "whole-batch-fit-v1",
                "active": list(range(realized.shape.features)),
                "categorical_columns": realized.columns,
                "unused_parameters": ["estimators"],
                "rng_policy": "r0-role-keyed-v1",
                "probabilities": "unavailable for batch-fitted target mapping",
                "resource_admission": request.admit(),
            }
        ),
        x,
        targets,
        scores,
        None,
        permutation[: request.context_rows],
        permutation[request.context_rows :],
        tuple(str(i) for i in range(realized.shape.classes)),
        tuple(schema),
        "native-variable-v1",
    )
