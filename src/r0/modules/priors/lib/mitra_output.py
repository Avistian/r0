"""Native task outputs from independent fitted Mitra populations."""

from dataclasses import asdict

import torch

from r0.modules.priors.lib.mitra_compact import CompactMitraPopulation
from r0.modules.priors.lib.mitra_recipe import (
    MitraRecipe,
    RealizedMitraRecipe,
    mitra_stream,
    realize_mitra,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


def generate_mitra(
    recipe: MitraRecipe | RealizedMitraRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if device != "cpu":
        raise ValueError("Mitra task generation requires CPU")
    mitra_stream(seed, task_id, "identity")
    if isinstance(recipe, RealizedMitraRecipe):
        if (recipe.seed, recipe.task_id) != (seed, task_id):
            raise ValueError(
                "realized Mitra identity cannot change; use its request for a new task"
            )
        realized = recipe
        realized.__post_init__()
    else:
        realized = realize_mitra(recipe, seed=seed, task_id=task_id)
    request, population = realized.request, realized.population
    task = request.task
    if isinstance(population, CompactMitraPopulation):
        inputs, scores = population.materialize()
    else:
        dtype = torch.float32 if request.plan.fp32 else torch.float64
        inputs = torch.tensor(population.inputs, dtype=dtype)
        scores = torch.tensor(population.predictions, dtype=dtype)
    targets = scores[:, 0].to(torch.int64) if task.classes else scores[:, 0].clone()
    schema = tuple(
        TrainingFeature("categorical", tuple(str(i) for i in range(count)))
        if count
        else TrainingFeature()
        for count in population.fit.cardinalities
    )
    source_config = asdict(realized)
    source_config["request"] = {
        k: v for k, v in source_config["request"].items() if k not in ("context_rows", "split")
    }
    source_id = record_fingerprint((source_config, seed, task_id))
    permutation = torch.tensor(
        mitra_stream(seed, task_id, f"split-{request.split}").permutation(request.rows)
    )
    return TrainingTask(
        source_id,
        record_fingerprint((source_id, request.split, request.context_rows)),
        task.task_type,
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
                "family": "mitra",
                "lifecycle": "independent-fit-fresh-predict-v1",
                "feature_policy": population.feature_policy,
                "rng_policy": "r0-role-keyed-v1",
                "active": list(range(request.plan.input_width)),
                "probabilities": "hard backend predictions; no probability target law",
            }
        ),
        inputs,
        targets,
        scores,
        None,
        permutation[: request.context_rows],
        permutation[request.context_rows :],
        tuple(str(i) for i in range(task.classes)),
        schema,
        "native-variable-v1",
    )
