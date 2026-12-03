"""Bounded frozen tree diagrams and original-population routing diagnostics."""

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from typing import Any, cast

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.explorer.lib.soft_tree_workbench import inspect_soft_trees
from r0.modules.explorer.lib.tree_observation_workbench import inspect_observed_trees
from r0.modules.priors.lib.direct_forest_decoding import direct_forest_from_dict
from r0.modules.priors.lib.probability_forest_recipe import ProbabilityForestRecipe

_TREE_VERSIONS = {
    "frozen-recursive-forest-function-v1",
    "frozen-oblivious-tree-function-v1",
    "frozen-fitted-tree-function-v1",
}


def _functions(value: Any, path: str = "recipe") -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(value, dict):
        value = cast(dict[str, Any], value)
        if value.get("version") in _TREE_VERSIONS:
            yield path, value
            return
        for key, child in value.items():
            if key in ("fits", "parameter_samples"):
                continue
            yield from _functions(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(cast(list[Any], value)):
            yield from _functions(child, f"{path}[{index}]")


def _validate(task: p.TrainingTask, raw: dict[str, Any], limits: p.CausalLimits) -> Any:
    record = json.loads(task.recipe_json)
    recipe = p.recipe_from_dict(raw, limits=limits)
    if record.get("observation") or task.missing_mask is not None:
        raise ValueError(
            "Tree routing requires the original source population; observed/masked task "
            "tree bindings are not available in this workbench yet."
        )
    expected = p.generate_task(recipe, seed=record["seed"], task_id=record["task_id"])
    for key in (
        "source_task_id",
        "episode_id",
        "task_type",
        "classes",
        "feature_schema",
        "mechanism_json",
    ):
        if getattr(task, key) != getattr(expected, key):
            raise ValueError("tree task identity/schema differs from complete frozen replay")
    for key in ("inputs", "targets", "scores", "probabilities", "context_indices", "query_indices"):
        actual, wanted = getattr(task, key), getattr(expected, key)
        if actual is None or wanted is None:
            if actual is not wanted:
                raise ValueError("tree task output differs from complete frozen replay")
        elif actual.dtype != wanted.dtype or not torch.equal(actual.cpu(), wanted.cpu()):
            raise ValueError("tree task tensors differ from complete frozen replay")
    return recipe


def _paths(nodes: list[dict[str, Any]], inputs: np.ndarray[Any, Any]) -> list[list[int]]:
    result: list[list[int]] = []
    for row in inputs:
        path = [0]
        while nodes[path[-1]]["left"] != -1:
            node = nodes[path[-1]]
            path.append(
                node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            )
        result.append(path)
    return result


def _card(
    name: str,
    nodes: list[dict[str, Any]],
    paths: list[list[int]] | None,
    owners: list[int],
    selected: Sequence[int],
    semantics: dict[str, Any],
) -> dict[str, Any]:
    occupancy = [0] * len(nodes)
    if paths is not None:
        for path in paths:
            for index in path:
                occupancy[index] += 1
    by_row = dict(zip(owners, paths, strict=True)) if paths is not None else {}
    return {
        "name": name,
        "nodes": [
            {**node, "occupancy": occupancy[i] if paths is not None else None}
            for i, node in enumerate(nodes)
        ],
        "paths": [{"row": row, "nodes": by_row[row]} for row in selected if row in by_row],
        "population_rows": len(owners) if paths is not None else None,
        "occupancy_scope": "all original rows owned by this tree"
        if paths is not None
        else "unavailable: function input binding not established",
        "semantics": semantics,
    }


def _recursive(
    source: Any,
    inputs: np.ndarray[Any, Any] | None,
    selected: Sequence[int],
    name: str,
    limits: p.CausalLimits,
) -> list[dict[str, Any]]:
    sampled = isinstance(source, p.SampledRecursiveForest)
    forests = source.forests if sampled else (source,)
    row_owned = sampled and source.plan.lifecycle == "fresh-forest-per-row"
    # Inspect the complete original input matrix before selecting rows. Slicing
    # first would rebind row-owned forests to the wrong original populations.
    paths = None if inputs is None else p.inspect_recursive_forest(source, inputs, limits=limits)
    result: list[dict[str, Any]] = []
    for population, forest in enumerate(forests):
        owners = [population] if row_owned else list(range(0 if inputs is None else len(inputs)))
        for member, tree in enumerate(forest.trees):
            nodes = [asdict(node) for node in tree.nodes]
            for index, node in enumerate(nodes):
                node["id"] = index
                node["comparison"] = "float64 input <= float64 threshold; equality goes left"
            selected_paths = None if paths is None else [list(paths[row][member]) for row in owners]
            result.append(
                _card(
                    f"{name} / population {population} / tree {member}",
                    nodes,
                    selected_paths,
                    owners,
                    selected,
                    {
                        "kind": "recursive",
                        "task": forest.task,
                        "classes": forest.classes,
                        "reduction": "arithmetic mean"
                        if forest.task == "regression"
                        else "majority vote",
                        "tie_break": forest.tie_break,
                        "row_owned": row_owned,
                    },
                )
            )
    return result


def _oblivious(
    function: Any, inputs: np.ndarray[Any, Any] | None, selected: Sequence[int], name: str
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for member, (features, thresholds, leaves) in enumerate(
        zip(function.features, function.thresholds, function.leaves, strict=True)
    ):
        nodes: list[dict[str, Any]] = []

        def expand(
            depth: int,
            code: int,
            nodes: list[dict[str, Any]] = nodes,
            features: Any = features,
            thresholds: Any = thresholds,
            leaves: Any = leaves,
        ) -> int:
            index = len(nodes)
            nodes.append(
                {
                    "id": index,
                    "depth": depth,
                    "left": -1,
                    "right": -1,
                    "value": list(leaves[code]) if depth == len(features) else [],
                    "leaf_code": code if depth == len(features) else None,
                    "comparison": (
                        "float64 input <= threshold; equality left; "
                        "depth 0 is least-significant bit"
                    ),
                }
            )
            if depth < len(features):
                nodes[index].update(
                    feature=features[depth],
                    threshold=thresholds[depth],
                    left=expand(depth + 1, code),
                    right=expand(depth + 1, code | (1 << depth)),
                )
            return index

        expand(0, 0)
        paths = None if inputs is None else _paths(nodes, inputs)
        owners = [] if inputs is None else list(range(len(inputs)))
        result.append(
            _card(
                f"{name} / tree {member}",
                nodes,
                paths,
                owners,
                selected,
                {"kind": "oblivious", "reduction": "arithmetic mean across trees"},
            )
        )
    return result


def _fitted(
    function: Any, inputs: np.ndarray[Any, Any] | None, selected: Sequence[int], name: str
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    scores = (
        None
        if inputs is None
        else p.inspect_fitted_tree_scores(function, torch.tensor(inputs, dtype=torch.float64))
    )
    for output_index, output in enumerate(function.outputs):
        for member, tree in enumerate(output.trees):
            nodes = [
                {
                    "id": i,
                    "feature": f,
                    "threshold": tree.thresholds[i],
                    "left": tree.left[i],
                    "right": tree.right[i],
                    "value": list(tree.values[i]),
                    "comparison": "input cast to float32 <= float64 threshold; equality goes left",
                }
                for i, f in enumerate(tree.features)
            ]
            paths = (
                None
                if inputs is None
                else _paths(nodes, inputs.astype(np.float32).astype(np.float64))
            )
            owners = [] if inputs is None else list(range(len(inputs)))
            result.append(
                _card(
                    f"{name} / output {output_index} / tree {member}",
                    nodes,
                    paths,
                    owners,
                    selected,
                    {
                        "kind": "fitted",
                        "reduction": output.combiner,
                        "classes": list(output.classes),
                        "initial": list(output.initial),
                        "learning_rate": output.learning_rate,
                        "stage": member // len(output.initial),
                        "stage_channel": member % len(output.initial),
                        "selected_output_scores": None
                        if scores is None
                        else np.asarray(
                            scores[output_index][list(selected)].detach().cpu().numpy()
                        ).tolist(),
                    },
                )
            )
    return result


def _bound_inputs(
    task: p.TrainingTask, raw: dict[str, Any], indices: list[int], limits: p.CausalLimits
) -> dict[str, np.ndarray[Any, Any]]:
    if raw.get("version") not in (
        "functional-causal-v1",
        "functional-causal-v2",
        "fitted-functional-causal-v1",
        "sampled-fitted-functional-causal-v1",
        "population-fitted-functional-causal-v1",
        "sampled-population-fitted-functional-causal-v1",
        "support-population-functional-causal-v1",
    ):
        return {}
    nodes = raw["nodes"]
    wanted = {
        i: node
        for i, node in enumerate(nodes)
        if node.get("function", {}).get("version") in _TREE_VERSIONS
    }
    if not wanted:
        return {}
    collected: dict[int, list[Any]] = {i: [] for i in wanted}
    for start in range(0, len(indices), 16):
        graph = p.explain_generation(task, indices[start : start + 16], limits=limits)
        steps = {step["id"]: step for step in graph["nodes"]}
        for i, node in wanted.items():
            parents = (
                [f"root-{i}"]
                if node.get("root") is not None
                else [f"causal-{j}" for j in node["parents"]]
            )
            parts = [steps[key] for key in parents]
            if any(part["column_indices"] != list(range(part["shape"][1])) for part in parts):
                continue
            values = np.concatenate(
                [np.asarray(part["values"], dtype=np.float64) for part in parts], axis=1
            )
            collected[i].extend(values.tolist())
    return {
        f"recipe.nodes[{i}].function": np.asarray(rows, dtype=np.float64)
        for i, rows in collected.items()
        if len(rows) == len(indices)
    }


def _admit_diagrams(trees: int, nodes: int, limits: p.CausalLimits) -> None:
    if trees > 64 or nodes > min(4096, limits.nodes) or nodes * 1024 > limits.working_bytes:
        raise ValueError("tree workbench diagram exceeds 64 trees, caller node or response limits")


def _recursive_size(source: Any) -> tuple[int, int]:
    forests = source.forests if isinstance(source, p.SampledRecursiveForest) else (source,)
    trees = [tree for forest in forests for tree in forest.trees]
    return len(trees), sum(len(tree.nodes) for tree in trees)


def _function_size(function: Any) -> tuple[int, int]:
    if isinstance(function, p.FrozenRecursiveForestFunction):
        return _recursive_size(function.source)
    if isinstance(function, p.FrozenTreeFunction):
        return len(function.features), sum(2 ** (len(row) + 1) - 1 for row in function.features)
    return (
        sum(len(output.trees) for output in function.outputs),
        sum(len(tree.features) for output in function.outputs for tree in output.trees),
    )


def inspect_tree_workbench(
    task: p.TrainingTask, indices: Sequence[int], *, limits: p.CausalLimits | None = None
) -> dict[str, Any]:
    """Retained trees with exact routing where original function inputs are proven."""
    cap = limits or p.CausalLimits()
    if (
        type(cap) is not p.CausalLimits
        or not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
    ):
        raise ValueError("tree workbench requires caller limits and 1..16 original row indices")
    if task.observation_truth is not None:
        return inspect_observed_trees(
            task, indices, lambda source, rows: inspect_tree_workbench(source, rows, limits=cap)
        )
    if task.inputs.shape[1] > 256:
        raise ValueError("tree workbench supports at most 256 input columns")
    complete = len(task.inputs) <= 256
    binding_rows = list(range(len(task.inputs))) if complete else list(dict.fromkeys(indices))
    selected = list(indices) if complete else [binding_rows.index(row) for row in indices]
    record = json.loads(task.recipe_json)
    raw = record["recipe"]
    recipe = _validate(task, raw, cap)
    trees: list[dict[str, Any]] = []
    if isinstance(recipe, ProbabilityForestRecipe):
        mechanism = json.loads(task.mechanism_json)
        structure = direct_forest_from_dict(mechanism["structure"]["recipe"], limits=cap)
        if not isinstance(structure, p.RealizedDirectForestRecipe):
            raise ValueError("probability forest lacks realized routing structure")
        _admit_diagrams(*_recursive_size(structure.forest), cap)
        values = task.inputs.detach().cpu().numpy()[binding_rows]
        if not complete and structure.forest.plan.lifecycle == "fresh-forest-per-row":
            values = None
        trees = _recursive(structure.forest, values, selected, "probability forest", cap)
        leaves = {tuple(key): value for key, value in mechanism["leaf_draws"]["leaves"]}
        member_count = structure.forest.plan.estimators
        for index, tree in enumerate(trees):
            population, member = divmod(index, member_count)
            for node in tree["nodes"]:
                if node["left"] == -1:
                    node["value"] = leaves[(population, member, node["id"])]
                    node["value_semantics"] = "class probability vector in vocabulary order"
            tree["semantics"].update(
                kind="probability forest",
                task="classification",
                classes=list(task.classes),
                reduction=recipe.reduction,
                emission=recipe.emission,
                weights=list(recipe.weights or (1.0,) * member_count),
                tie_break="smallest-class-index",
            )
    elif isinstance(recipe, p.RealizedDirectForestRecipe):
        _admit_diagrams(*_recursive_size(recipe.forest), cap)
        values = task.inputs.detach().cpu().numpy()[binding_rows]
        if not complete and recipe.forest.plan.lifecycle == "fresh-forest-per-row":
            values = None
        trees = _recursive(recipe.forest, values, selected, "direct forest", cap)
    else:
        functions = [
            (path, p.frozen_function_from_dict(frozen, limits=cap))
            for path, frozen in _functions(raw)
        ]
        sizes = [_function_size(function) for _, function in functions]
        _admit_diagrams(sum(size[0] for size in sizes), sum(size[1] for size in sizes), cap)
        bound = _bound_inputs(task, raw, binding_rows, cap)
        for path, function in functions:
            values = bound.get(path)
            if isinstance(function, p.FrozenRecursiveForestFunction):
                if (
                    not complete
                    and isinstance(function.source, p.SampledRecursiveForest)
                    and function.source.plan.lifecycle == "fresh-forest-per-row"
                ):
                    values = None
                trees.extend(_recursive(function.source, values, selected, path, cap))
            elif isinstance(function, p.FrozenTreeFunction):
                trees.extend(_oblivious(function, values, selected, path))
            elif isinstance(function, p.FrozenFittedTreeFunction):
                trees.extend(_fitted(function, values, selected, path))
    trees.extend(inspect_soft_trees(task, binding_rows, selected, cap))
    if not complete:
        for tree in trees:
            for path in tree["paths"]:
                path["row"] = binding_rows[path["row"]]
            for flow in tree.get("flows", []):
                flow["row"] = binding_rows[flow["row"]]
            for node in tree["nodes"]:
                node["occupancy"] = None
            tree["population_rows"] = None
            tree["occupancy_scope"] = (
                "unavailable: full-population occupancy exceeds 256-row bound; "
                "any shown paths refer only to selected original rows"
            )
    count = sum(len(tree["nodes"]) for tree in trees)
    if (
        len(trees) > 64
        or count > min(4096, cap.nodes)
        or len(json.dumps(trees)) > min(2 * 1024**2, cap.working_bytes)
    ):
        raise ValueError("tree workbench diagram exceeds 64 trees, caller node or response limits")
    return {
        "version": "tree-workbench-v1",
        "episode_id": task.episode_id,
        "source_task_id": task.source_task_id,
        "original_rows": list(indices),
        "trees": trees,
        "notice": (
            "Frozen tree mechanisms; leaf values and ensemble scores are distinct "
            "from final task targets. Zero-occupancy leaves remain visible."
        )
        if trees
        else (
            "No explicit recursive, oblivious or fitted split table was retained. "
            "A compiled soft-tree network has no uniquely recoverable tree topology; "
            "inspect its architecture instead."
        ),
        "targets": np.asarray(task.targets[list(indices)].detach().cpu().numpy()).tolist(),
        "scores": np.asarray(task.scores[list(indices)].detach().cpu().numpy()).tolist(),
        "probabilities": None
        if task.probabilities is None
        else np.asarray(task.probabilities[list(indices)].detach().cpu().numpy()).tolist(),
    }
