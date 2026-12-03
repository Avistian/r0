"""Resolve replay-validated component inputs and exact retained tree evaluators."""

import json
from functools import partial
from typing import Any, cast

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.explorer.lib import tree_workbench as workbench
from r0.modules.explorer.lib.soft_tree_workbench import inspect_soft_trees
from r0.modules.explorer.lib.tree_runtime_source import tree_runtime_source, tree_source_rows
from r0.modules.priors.lib.direct_forest_decoding import direct_forest_from_dict
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_frozen_function
from r0.modules.priors.lib.probability_forest import pool_leaf_probabilities
from r0.modules.priors.lib.probability_forest_recipe import ProbabilityForestRecipe
from r0.modules.priors.lib.recursive_forest_evaluation import evaluate_recursive_forest
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector


def _recursive_values(function: Any, limits: p.CausalLimits, values: torch.Tensor) -> Any:
    return evaluate_recursive_forest(function, values.numpy(), limits=limits)


def _frozen_values(function: Any, limits: p.CausalLimits, values: torch.Tensor) -> Any:
    return evaluate_frozen_function(function, values, limits=limits)


def response_components(task: p.TrainingTask, row: int, limits: p.CausalLimits) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    raw = record["recipe"]
    recipe = workbench._validate(task, raw, limits)  # pyright: ignore[reportPrivateUsage]
    result: dict[str, Any] = {}
    if isinstance(recipe, (p.RealizedDirectForestRecipe, ProbabilityForestRecipe)):
        probability = isinstance(recipe, ProbabilityForestRecipe)
        mechanism = json.loads(task.mechanism_json)
        direct = (
            direct_forest_from_dict(mechanism["structure"]["recipe"], limits=limits)
            if probability
            else recipe
        )
        if not isinstance(direct, p.RealizedDirectForestRecipe):
            raise ValueError("probability structure must be a realized forest")
        owner = row if direct.forest.plan.lifecycle == "fresh-forest-per-row" else 0
        forest = direct.forest.forests[owner]
        if isinstance(recipe, ProbabilityForestRecipe):
            leaves = {tuple(key): value for key, value in mechanism["leaf_draws"]["leaves"]}

            def evaluate(values: torch.Tensor) -> Any:
                paths = p.inspect_recursive_forest(forest, values.numpy(), limits=limits)
                members = np.asarray(
                    [
                        [leaves[(owner, i, path[-1])] for i, path in enumerate(paths_row)]
                        for paths_row in paths
                    ],
                    dtype=np.float64,
                )
                return pool_leaf_probabilities(
                    members, recipe.weights or (1.0,) * len(forest.trees), recipe.reduction
                )
        else:

            def evaluate(values: torch.Tensor) -> Any:
                return evaluate_recursive_forest(forest, values.numpy(), limits=limits)

        result["probability forest" if probability else "direct forest"] = {
            "input": task.inputs[row].cpu().double(),
            "evaluate": evaluate,
            "kind": "probabilities" if probability else forest.task,
            "semantics": {
                "reduction": recipe.reduction
                if isinstance(recipe, ProbabilityForestRecipe)
                else "mean"
                if forest.task == "regression"
                else "majority",
                "tie_break": "smallest-class-index" if probability else forest.tie_break,
                "row_population": owner,
                "emission": "not resampled" if probability else "deterministic",
                "classes": list(task.classes),
                "weights": list(recipe.weights or (1.0,) * len(forest.trees))
                if isinstance(recipe, ProbabilityForestRecipe)
                else None,
            },
        }
    function_raw, prefix = tree_runtime_source(recipe, raw)
    bound = {
        key.replace("recipe", prefix, 1): value
        for key, value in workbench._bound_inputs(task, function_raw, [row], limits).items()  # pyright: ignore[reportPrivateUsage]
    }  # pyright: ignore[reportPrivateUsage]
    for path, frozen in workbench._functions(function_raw, prefix):  # pyright: ignore[reportPrivateUsage]
        if path not in bound:
            continue
        function = p.frozen_function_from_dict(frozen, limits=limits)
        if isinstance(function, p.FrozenRecursiveForestFunction) and isinstance(
            function.source, p.SampledRecursiveForest
        ):
            owner = row if function.source.plan.lifecycle == "fresh-forest-per-row" else 0
            forest = function.source.forests[owner]
            evaluator = partial(_recursive_values, forest, limits)
        else:
            evaluator = partial(_frozen_values, function, limits)
        result[path] = {
            "input": torch.tensor(bound[path][0], dtype=torch.float64),
            "evaluate": evaluator,
            "kind": "component output",
            "function": function,
            "semantics": {
                "version": frozen["version"],
                "source_row_mapping": tree_source_rows(recipe, [row]),
                "output": (
                    "exact frozen component output before downstream graph and target adapter"
                ),
            },
        }
    for item in result.values():
        function = item.get("function")
        if isinstance(function, FrozenXGBoostVector):
            item["semantics"].update(
                objective=function.objective,
                initial=list(function.initial),
                routing="float32 input and threshold; strict < left, equality right",
                reduction=(
                    "initial plus retained vector leaves accumulated in float32; "
                    "objective transform"
                ),
            )
        if isinstance(function, p.FrozenFittedTreeFunction):
            item["semantics"]["outputs"] = [
                {
                    "combiner": output.combiner,
                    "classes": list(output.classes),
                    "initial": list(output.initial),
                    "learning_rate": output.learning_rate,
                }
                for output in function.outputs
            ]
    soft = inspect_soft_trees(task, [row], [0], limits)
    receipt = record.get("construction", {})
    members = receipt.get("members", [receipt.get("sampled")])
    for tree in soft:
        member = p.sampled_tree_extension_from_dict(
            members[tree["semantics"]["member_index"]], limits=limits
        )
        soft_function = cast(Any, member.recipe).function
        result[tree["name"]] = {
            "input": task.inputs[row].cpu().double(),
            "evaluate": partial(_frozen_values, soft_function, limits),
            "kind": "soft component output",
            "semantics": {
                **tree["semantics"],
                "output": (
                    "exact compiled source member before ensemble reduction; "
                    "ensemble weights are metadata, not applied to this component"
                ),
            },
        }
    return result
