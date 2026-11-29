"""Probability forest task emission and independent archive reconstruction."""

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from r0.modules.priors.lib.direct_forest_output import generate_direct_forest
from r0.modules.priors.lib.direct_forest_recipe import direct_forest_stream, realize_direct_forest
from r0.modules.priors.lib.probability_forest import probability_forest_values
from r0.modules.priors.lib.probability_forest_recipe import (
    ProbabilityForestRecipe,
    probability_forest_from_dict,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.representatives import encode, record_fingerprint

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def _materialize(recipe: ProbabilityForestRecipe, seed: int, task_id: int):
    recipe.admit()
    realized = realize_direct_forest(recipe.structure, seed=seed, task_id=task_id)
    source = generate_direct_forest(realized, seed=seed, task_id=task_id)
    probabilities, receipt = probability_forest_values(
        realized.forest,
        np.asarray(realized.population.inputs, dtype=np.float64),
        recipe.leaves,
        rng=direct_forest_stream(seed, task_id, "probability-leaves"),
        weights=recipe.weights or (1.0,) * recipe.structure.plan.estimators,
        reduction=recipe.reduction,
        limits=recipe.structure.limits,
        raw_limits=recipe.structure.raw_limits,
    )
    ledger = RawDrawLedger(limits=recipe.structure.raw_limits)
    if recipe.emission == "sample":
        with ledger.transaction(direct_forest_stream(seed, task_id, "probability-emission")) as (
            staged,
            draws,
        ):
            uniforms = draws.draw(
                staged,
                owner=("probability-forest",),
                role="emission",
                distribution="random",
                shape=(len(probabilities),),
            )
        cdf = probabilities.cumsum(axis=1)
        cdf[:, -1] = 1.0
        labels = (uniforms[:, None] >= cdf).sum(axis=1)
    else:
        labels = probabilities.argmax(axis=1)
    card = {
        "family": "probability-forest",
        "active": list(range(recipe.structure.plan.input_width)),
        "structure": json.loads(source.recipe_json),
        "leaf_draws": receipt,
        "emission_draws": [asdict(draw) for draw in ledger.freeze()],
        "leaf_prior": asdict(recipe.leaves),
        "reduction": recipe.reduction,
        "emission": recipe.emission,
        "tie_rule": "smallest-class-index",
        "admission": recipe.admit(),
    }
    controls = asdict(recipe)
    controls["structure"] = {
        k: v for k, v in controls["structure"].items() if k not in ("context_rows", "split")
    }
    source_id = record_fingerprint((source.source_task_id, controls, seed, task_id))
    episode_id = record_fingerprint(
        (source_id, recipe.structure.split, recipe.structure.context_rows)
    )
    return source, probabilities, labels, card, source_id, episode_id


def generate_probability_forest(
    recipe: ProbabilityForestRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> "TrainingTask":
    from r0.modules.priors.lib.training_task import TrainingTask

    if device != "cpu":
        raise ValueError("probability forests require CPU")
    source, probabilities, labels, card, source_id, episode_id = _materialize(recipe, seed, task_id)
    return TrainingTask(
        source_id,
        episode_id,
        recipe.task.task_type,
        encode(
            {
                "recipe": asdict(recipe),
                "seed": seed,
                "task_id": task_id,
                "execution": {"implementation": recipe.version, "device": "cpu"},
            }
        ),
        encode(card),
        source.inputs,
        torch.tensor(labels, dtype=torch.int64),
        torch.tensor(probabilities, dtype=torch.float64),
        torch.tensor(probabilities, dtype=torch.float64),
        source.context_indices,
        source.query_indices,
        tuple(str(i) for i in range(recipe.leaves.classes)),
        source.feature_schema,
        "native-variable-v1",
    )


def validate_probability_forest_task(task: "TrainingTask") -> None:
    from r0.modules.priors.lib.causal_limits import CausalLimits

    record: dict[str, Any] = json.loads(task.recipe_json)
    if record.get("recipe", {}).get("version") != "probability-forest-request-r0-v1":
        return
    if set(record) != {"recipe", "seed", "task_id", "execution"} or record["execution"] != {
        "implementation": "probability-forest-request-r0-v1",
        "device": "cpu",
    }:
        raise ValueError("probability forest execution record differs")
    limits = CausalLimits(**record["recipe"]["structure"]["limits"])
    recipe = probability_forest_from_dict(record["recipe"], limits=limits)
    source, probabilities, labels, card, source_id, episode_id = _materialize(
        recipe, record["seed"], record["task_id"]
    )
    expected = torch.tensor(probabilities, dtype=torch.float64)
    if (
        task.inputs.dtype != torch.float64
        or task.scores.dtype != torch.float64
        or task.probabilities is not None
        and task.probabilities.dtype != torch.float64
        or task.context_indices.dtype != torch.int64
        or task.query_indices.dtype != torch.int64
        or task.source_task_id != source_id
        or task.episode_id != episode_id
        or task.mechanism_json != encode(card)
        or task.task_type != recipe.task.task_type
        or task.target_origin != "native-variable-v1"
        or task.feature_schema != source.feature_schema
        or task.classes != tuple(str(i) for i in range(recipe.leaves.classes))
        or not torch.equal(task.inputs, source.inputs)
        or not torch.equal(task.targets, torch.tensor(labels, dtype=torch.int64))
        or not torch.equal(task.scores, expected)
        or task.probabilities is None
        or not torch.equal(task.probabilities, expected)
        or not torch.equal(task.context_indices, source.context_indices)
        or not torch.equal(task.query_indices, source.query_indices)
    ):
        raise ValueError("probability forest task differs from complete source replay")
