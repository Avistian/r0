"""Actual vector-leaf split tables; XGBoost equality routes right after float32 cast."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector, evaluate_xgboost_vector


def inspect_xgboost_trees(
    function: FrozenXGBoostVector,
    inputs: np.ndarray[Any, Any] | None,
    selected: Sequence[int],
    name: str,
) -> list[dict[str, Any]]:
    outputs = None if inputs is None else evaluate_xgboost_vector(function, inputs)
    margins = None if inputs is None else evaluate_xgboost_vector(function, inputs, margin=True)
    values = None if inputs is None else inputs.astype(np.float32)
    cards: list[dict[str, Any]] = []
    for member, tree in enumerate(function.trees):
        paths: list[list[int]] = []
        if values is not None:
            for row in values:
                path = [0]
                while tree.features[path[-1]] >= 0:
                    node = path[-1]
                    value = row[tree.features[node]]
                    left = (
                        tree.default_left[node]
                        if np.isnan(value)
                        else value < np.float32(tree.thresholds[node])
                    )
                    path.append(tree.left[node] if left else tree.right[node])
                paths.append(path)
        nodes = [
            {
                "id": node,
                "feature": tree.features[node],
                "threshold": tree.thresholds[node],
                "left": tree.left[node],
                "right": tree.right[node],
                "value": list(tree.values[node]),
                "default_left": tree.default_left[node],
                "comparison": "float32(input) < float32(threshold) goes left; equality goes right",
                "occupancy": sum(node in path for path in paths) if values is not None else None,
            }
            for node in range(len(tree.features))
        ]
        cards.append(
            {
                "name": f"{name} / tree {member}",
                "nodes": nodes,
                "paths": [{"row": row, "nodes": paths[row]} for row in selected]
                if values is not None
                else [],
                "population_rows": len(inputs) if inputs is not None else None,
                "occupancy_scope": "all original rows"
                if inputs is not None
                else "unavailable: component input binding not established",
                "semantics": {
                    "kind": "xgboost vector",
                    "objective": function.objective,
                    "initial": list(function.initial),
                    "backend_version": function.backend_version,
                    "reduction": (
                        "initial margin plus retained vector leaves, accumulated in float32; "
                        "then objective transform"
                    ),
                    "routing": (
                        "strict < in float32; equality right; retained default branch for NaN"
                    ),
                    "outputs": outputs[list(selected)].tolist() if outputs is not None else None,
                    "margins": margins[list(selected)].tolist() if margins is not None else None,
                    "input_scope": (
                        "retained component input channels, "
                        "not necessarily observed feature columns"
                    ),
                },
            }
        )
    return cards
