"""Independent NumPy/scalar interpretation of the bounded extension witness records."""

import math
from typing import Any

import numpy as np


def affine(record: dict[str, Any], rows: np.ndarray) -> np.ndarray:
    if record["mask"] or record["multiplier"] != 1 or record["placement"] != "after":
        raise ValueError("unsupported independent affine controls")
    value = rows @ np.asarray(record["matrix"], dtype=float).T + record["bias"]
    activation = record["activation"]
    kind = activation["kind"]
    if kind == "identity":
        return value
    if kind == "tanh":
        return np.tanh(value)
    if kind == "sin":
        return np.sin(value)
    if kind == "category-subset-v1":
        controls = dict(activation["parameters"])
        codes = [controls[f"category_{i}"] for i in range(controls["count"])]
        return np.isin(value, codes).astype(float)
    raise ValueError(f"unsupported independent activation {kind}")


def network(record: dict[str, Any], rows: np.ndarray) -> np.ndarray:
    states = [rows]
    for block in record["blocks"]:
        if block["skips"]:
            raise ValueError("independent witness does not admit skips")
        inputs = np.concatenate([states[i] for i in block["parents"]], axis=1)
        experts = [affine(expert, inputs) for expert in block["experts"]]
        if block["gate"] is None:
            if len(experts) != 1:
                raise ValueError("ungated witness must have one expert")
            value = experts[0]
        else:
            logits = affine(block["gate"], inputs)
            exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights = exponentials / exponentials.sum(axis=1, keepdims=True)
            value = sum(weights[:, i, None] * expert for i, expert in enumerate(experts))
        states.append(value)
    return states[-1]


def entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-sum(v * math.log2(v) for v in p))


def inspect(recipe: dict[str, Any], rows: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    if (
        recipe.get("nodes")
        and recipe["nodes"][1]["function"]["version"] == "frozen-oblivious-tree-function-v1"
    ):
        from oblivious import inspect_oblivious

        return inspect_oblivious(recipe, rows)
    if recipe["version"] == "standalone-network-v1":
        function = recipe["network"]
        blocks = function["blocks"]
        leaves = [i + 1 for i, b in enumerate(blocks) if b["gate"] is None]
        masses = {len(blocks): np.ones(len(rows))}
        depths = {len(blocks): 0}
        for state in range(len(blocks), 0, -1):
            block = blocks[state - 1]
            if block["gate"] is None:
                continue
            # Compiled binary gates depend only on original inputs. Child values
            # occupy trailing zero-coefficient columns, so no evaluator is needed.
            gate = block["gate"]
            matrix = np.asarray(gate["matrix"])[:, : rows.shape[1]]
            logits = rows @ matrix.T + gate["bias"]
            z = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities = z / z.sum(axis=1, keepdims=True)
            for i, child in enumerate(block["parents"][1:]):
                masses[child] = masses[state] * probabilities[:, i]
                depths[child] = depths[state] + 1
        mass = np.column_stack([masses[i] for i in leaves])
        if not np.allclose(mass.sum(axis=1), 1, atol=1e-14):
            raise AssertionError("soft leaf probabilities do not sum to one")
        counts = mass.sum(axis=0)
        return network(function, rows), {
            "occupancy_semantics": "soft path probability mass, not hard routing",
            "leaf_counts": counts.tolist(),
            "empty_leaves": int(sum(counts == 0)),
            "leaf_entropy_bits": entropy(counts),
            "realized_depth": max(depths.values()),
            "paths_or_masses": mass.tolist(),
            "leaf_count": len(leaves),
        }
    nodes = recipe["nodes"]
    projection = nodes[1]["function"]
    values = (
        rows @ np.asarray(projection["matrix"]).T
        if projection["version"] == "frozen-linear-function-v1"
        else network(projection, rows)
    )
    tree = nodes[2]["function"]["source"]["trees"][0]["nodes"]
    paths, selected = [], []
    for row in values:
        path = [0]
        while tree[path[-1]]["left"] != -1:
            node = tree[path[-1]]
            path.append(
                node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            )
        paths.append(path)
        selected.append(int(tree[path[-1]]["value"][0]))
    models = [nodes[i]["function"] for i in range(3, len(nodes) - 1, 3)]
    all_values = [network(model, rows) for model in models]
    output = np.array([all_values[leaf][i] for i, leaf in enumerate(selected)])
    counts = np.bincount(selected, minlength=len(models))
    return output, {
        "occupancy_semantics": "hard path row counts",
        "leaf_counts": counts.tolist(),
        "empty_leaves": int(sum(counts == 0)),
        "leaf_entropy_bits": entropy(counts),
        "realized_depth": max(n["depth"] for n in tree),
        "paths_or_masses": paths,
        "leaf_count": len(models),
    }


def labels(scores: np.ndarray, task: str) -> np.ndarray:
    if task == "regression":
        return scores[:, 0]
    if task == "binary":
        return (scores[:, 0] > 0).astype(int)
    return scores.argmax(axis=1)


def compare(left: np.ndarray, right: np.ndarray, task: str) -> dict[str, Any]:
    result: dict[str, Any] = {"equal_output_fraction": float(np.mean(left == right))}
    if task == "regression":
        a, b = left.reshape(-1), right.reshape(-1)
        result["pearson"] = (
            float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None
        )
        result["class_decision_disagreement"] = None
    else:
        result["pearson"] = None
        result["class_decision_disagreement"] = float(
            np.mean(labels(left, task) != labels(right, task))
        )
    return result
