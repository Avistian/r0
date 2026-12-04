"""Bounded retained-row Mitra inspection without reconstructing fitted estimators."""

import json
from collections.abc import Callable, Sequence
from dataclasses import fields
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_tree_evaluation import inspect_fitted_tree_scores
from r0.modules.priors.lib.mitra_decoding import mitra_from_dict
from r0.modules.priors.lib.mitra_output import generate_mitra
from r0.modules.priors.lib.mitra_recipe import RealizedMitraRecipe
from r0.modules.priors.lib.training_task import TrainingTask


def mitra_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("Mitra inspection transport fields differ")
    recipe = mitra_from_dict(record["recipe"], limits=limits or CausalLimits())
    if type(recipe) is not RealizedMitraRecipe:
        raise ValueError("Mitra inspection requires a retained realized source")
    expected = generate_mitra(recipe, seed=record["seed"], task_id=record["task_id"])
    # Validate every task field, including rows outside the requested window.
    for field in fields(TrainingTask):
        actual, wanted = getattr(task, field.name), getattr(expected, field.name)
        if isinstance(actual, torch.Tensor) and isinstance(wanted, torch.Tensor):
            equal = (
                actual.layout == wanted.layout
                and actual.dtype == wanted.dtype
                and actual.shape == wanted.shape
                and torch.equal(actual.cpu(), wanted)
            )
        elif field.name in ("recipe_json", "mechanism_json"):
            if not isinstance(actual, str) or not isinstance(wanted, str):
                raise ValueError("Mitra metadata must be serialized JSON")
            equal = exact_frozen_equal(json.loads(actual), json.loads(wanted))
        else:
            equal = exact_frozen_equal(actual, wanted)
        if not equal:
            raise ValueError(f"Mitra task {field.name} differs from retained-source replay")
    rows = list(indices)
    inputs = expected.inputs[rows]
    fit = recipe.population.fit
    function = fit.function
    output = function.outputs[0]
    add(
        "inputs",
        "Independent prediction inputs",
        [],
        "retained prediction rows sharing the fit-population feature laws",
        inputs,
        {
            "feature_policy": recipe.population.feature_policy,
            "cardinalities": fit.cardinalities,
            "fitting_rows": fit.plan.rows,
            "prediction_rows": recipe.population.rows,
        },
    )
    scores = inspect_fitted_tree_scores(function, inputs)[0]
    add(
        "backend-scores",
        "Frozen backend scores",
        ["inputs"],
        "float32 tree routing followed by the retained ensemble combiner",
        scores,
        {
            "family": fit.plan.family,
            "combiner": output.combiner,
            "classes": output.classes,
            "trees": len(output.trees),
            "learning_rate": output.learning_rate,
            "semantics": "internal scores; emitted task targets remain hard predictions",
        },
    )
    add(
        "signal",
        "Native prediction",
        ["backend-scores"],
        "class at first maximal score, or scalar regression prediction",
        expected.scores[rows],
        {"task_type": expected.task_type, "classes": expected.classes},
    )
    add(
        "target",
        "Native target",
        ["signal"],
        "native class index or unnormalized regression prediction",
        expected.targets[rows],
        {"target_origin": expected.target_origin},
    )
    return {
        "version": "generation-graph-v1",
        "kind": "mitra",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "signal_max_error": 0.0,
        "target_max_error": 0.0,
    }
