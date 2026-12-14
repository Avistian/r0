"""Direct labels/values are evaluated in original row order before the context split."""

from dataclasses import asdict

import numpy as np
import torch

from r0.modules.priors.lib.direct_forest_recipe import (
    DirectForestRecipe,
    RealizedDirectForestRecipe,
    direct_forest_stream,
    realize_direct_forest,
)
from r0.modules.priors.lib.recursive_forest_evaluation import evaluate_recursive_forest
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


def generate_direct_forest(
    recipe: DirectForestRecipe | RealizedDirectForestRecipe,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
) -> TrainingTask:
    if device != "cpu":
        raise ValueError("direct forest task generation requires CPU")
    direct_forest_stream(seed, task_id, "identity")
    if isinstance(recipe, RealizedDirectForestRecipe):
        if (recipe.seed, recipe.task_id) != (seed, task_id):
            raise ValueError("realized direct forest identity cannot change; use its request")
        realized = recipe
        realized.__post_init__()
    else:
        realized = realize_direct_forest(recipe, seed=seed, task_id=task_id)
    request = realized.request
    dtype = torch.float32 if request.plan.fp32 else torch.float64
    inputs = np.asarray(
        realized.population.inputs, dtype=np.float32 if request.plan.fp32 else np.float64
    )
    values = evaluate_recursive_forest(realized.forest, inputs, limits=request.limits)
    targets = (
        torch.tensor(values, dtype=torch.int64)
        if request.plan.classes
        else torch.tensor(values[:, 0], dtype=dtype)
    )
    scores = targets.to(dtype)[:, None]
    schema = tuple(
        TrainingFeature("categorical", tuple(str(i) for i in range(c))) if c else TrainingFeature()
        for c in realized.population.cardinalities
    )
    source_config = asdict(realized)
    source_config["request"] = {
        k: v for k, v in source_config["request"].items() if k not in ("context_rows", "split")
    }
    source_id = record_fingerprint((source_config, seed, task_id))
    indices = torch.tensor(
        direct_forest_stream(seed, task_id, f"split-{request.split}").permutation(request.rows)
    )
    return TrainingTask(
        source_id,
        record_fingerprint((source_id, request.split, request.context_rows)),
        request.task.task_type,
        encode(
            {
                "recipe": asdict(realized),
                "seed": seed,
                "task_id": task_id,
                "execution": {"implementation": realized.version, "device": "cpu"},
            }
        ),
        encode(
            {
                "family": "direct-forest",
                "source": request.plan.source,
                "lifecycle": request.plan.lifecycle,
                "row_ownership": "original population index",
                "rng_policy": "r0-role-keyed-v1",
                "active": list(range(request.plan.input_width)),
                "admission": request.admit(),
            }
        ),
        torch.tensor(inputs, dtype=dtype),
        targets,
        scores,
        None,
        indices[: request.context_rows],
        indices[request.context_rows :],
        tuple(str(i) for i in range(request.plan.classes)),
        schema,
        "native-variable-v1",
    )
