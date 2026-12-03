"""Receipt-proven soft tree source topology and probability mass diagnostics."""

import json
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.tree_extension_source_inspection import inspect_sampled_tree_source


def inspect_soft_trees(
    task: p.TrainingTask, rows: list[int], selected: list[int], limits: p.CausalLimits
) -> list[dict[str, Any]]:
    """Use complete replay receipts, never infer source trees from network weights."""
    record = json.loads(task.recipe_json)
    receipt = record.get("construction", {})
    version = receipt.get("version", "")
    if version == "r0-tree-construction-v1":
        members = [p.sampled_tree_extension_from_dict(receipt["sampled"], limits=limits)]
        expected = members[0].recipe
        weights, reduction = [1.0], "single source"
    elif version in {f"r0-tree-ensemble-construction-v{i}" for i in range(1, 5)}:
        members = [
            p.sampled_tree_extension_from_dict(raw, limits=limits) for raw in receipt["members"]
        ]
        weights, reduction = receipt["weights"], receipt["reduction"]
        # Caller caps admit the archived source; they must not rewrite its
        # embedded limits when reconstructing the receipt identity.
        retained = p.recipe_from_dict(record["recipe"], limits=limits)
        if not isinstance(retained, p.FunctionalCausalRecipe):
            raise ValueError("soft ensemble requires its retained functional recipe")
        expected = p.score_ensemble_recipe(
            tuple(member.recipe for member in members),
            weights=tuple(weights),
            reduction=reduction,
            limits=p.CausalLimits(**record["recipe"].get("limits", {})),
        )
    else:
        return []
    if any(receipt[key] != record[key] for key in ("seed", "task_id")) or json.dumps(
        asdict(expected), sort_keys=True
    ) != json.dumps(record["recipe"], sort_keys=True):
        raise ValueError("soft tree construction does not match the retained task recipe")
    # NetworkRecipe observes every channel of its identity root. The public
    # ensemble compiler enforces precisely those same shared root observations.
    values = task.inputs[rows].detach().cpu().to(torch.float64)
    result: list[dict[str, Any]] = []
    total_nodes = 0
    for member_index, member in enumerate(members):
        if member.family not in ("soft", "soft-pruned"):
            continue
        source = inspect_sampled_tree_source(member)
        total_nodes += len(source)
        if (
            len(result) >= 64
            or total_nodes > min(4096, limits.nodes)
            or total_nodes * 1024 > limits.working_bytes
        ):
            raise ValueError("soft tree source diagram exceeds caller resource limits")
        masses = torch.zeros((len(rows), len(source)), dtype=torch.float64)
        masses[:, 0] = 1.0
        gates: dict[int, list[float]] = {}
        nodes: list[dict[str, Any]] = []
        for index, node in enumerate(source):
            if isinstance(node, p.SoftTreeBranch):
                gate = (
                    (values @ torch.tensor(node.weights, dtype=torch.float64) - node.threshold)
                    / node.temperature
                ).sigmoid()
                masses[:, node.left] = masses[:, index] * (1.0 - gate)
                masses[:, node.right] = masses[:, index] * gate
                gates[index] = np.asarray(gate.numpy()).tolist()
                detail = {
                    **asdict(node),
                    "comparison": (
                        "right mass = sigmoid((weights @ x - threshold) / temperature); "
                        "equality sends half to each child"
                    ),
                }
            else:
                detail = {"left": -1, "right": -1, "leaf_model": asdict(node)}
            nodes.append({"id": index, **detail, "occupancy": float(masses[:, index].sum())})
        result.append(
            {
                "name": f"construction.members[{member_index}] / {member.family} source",
                "nodes": nodes,
                "paths": [],
                "flows": [
                    {
                        "row": row,
                        "masses": np.asarray(masses[row].numpy()).tolist(),
                        "right_probabilities": {str(i): gates[i][row] for i in gates},
                    }
                    for row in selected
                ],
                "population_rows": len(rows),
                "occupancy_scope": (
                    "all original rows; occupancy is probability mass, not hard row counts"
                ),
                "semantics": {
                    "kind": "soft",
                    "family": member.family,
                    "member_index": member_index,
                    "reduction": reduction,
                    "ensemble_weights": weights,
                    "source_receipt_version": member.version,
                    "source_recipe_fingerprint": p.record_fingerprint(asdict(member.recipe)),
                    "routing": "Both children receive probability mass; no hard leaf assignment.",
                    "leaf_output": (
                        "Retained affine model and activation, mixed by leaf probability mass."
                    ),
                },
            }
        )
    # Ensure no nonfinite diagnostic payload leaves this public boundary.
    if any(not np.isfinite(node["occupancy"]) for tree in result for node in tree["nodes"]):
        raise ValueError("nonfinite soft probability mass")
    return result
