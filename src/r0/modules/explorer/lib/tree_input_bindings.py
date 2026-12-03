"""Bind retained component inputs using validated original-row trace values."""

import json
from typing import Any

import numpy as np

from r0.modules import priors as p
from r0.modules.explorer.lib.tree_runtime_source import tree_trace_prefix

TREE_VERSIONS = {
    "frozen-recursive-forest-function-v1",
    "frozen-oblivious-tree-function-v1",
    "frozen-fitted-tree-function-v1",
    "frozen-xgboost-vector-v1",
}


def bound_tree_inputs(
    task: p.TrainingTask, raw: dict[str, Any], indices: list[int], limits: p.CausalLimits
) -> dict[str, np.ndarray[Any, Any]]:
    # Full task replay has proved that the TabForest evaluator consumes emitted
    # (already quantized) inputs directly, before its retained target map.
    if raw.get("version") == "tabforest-batch-realized-r0-v1":
        return {"recipe.fit.function": task.inputs[indices].detach().cpu().numpy()}
    if raw.get("version") not in (
        "functional-causal-v1",
        "functional-causal-v2",
        "xgboost-fitted-functional-causal-v1",
        "sampled-xgboost-functional-causal-v1",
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
        if node.get("function", {}).get("version") in TREE_VERSIONS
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
            trace_prefix = tree_trace_prefix(json.loads(task.recipe_json))
            parts = [steps[trace_prefix + key] for key in parents]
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
