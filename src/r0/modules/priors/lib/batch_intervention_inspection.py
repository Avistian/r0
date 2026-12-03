"""Bounded original-row tables separate retained fitting populations from changed states."""

import json
from collections.abc import Sequence
from typing import Any

from r0.modules.priors.lib.batch_intervention_evaluation import evaluate_batch_intervention
from r0.modules.priors.lib.batch_intervention_output import validate_batch_intervention_task
from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.training_task import TrainingTask


def explain_batch_intervention(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
):
    if component is not None or type(column_start) is not int or not 0 <= column_start <= 4095:
        raise ValueError("matched batch inspection requires whole graph and bounded columns")
    if not 1 <= len(indices) <= 16 or any(
        type(i) is not int or not 0 <= i < len(task.inputs) for i in indices
    ):
        raise ValueError("matched batch inspection requires bounded original rows")
    recipe = validate_batch_intervention_task(task, limits=limits or CausalLimits())
    _, _, _, _, states, readouts = evaluate_batch_intervention(recipe)
    batch = recipe.source.batch
    plans = (
        batch.plan.mechanisms.nodes if isinstance(batch, TypedBatchGraphPass) else batch.plan.nodes
    )
    nodes: list[dict[str, Any]] = []
    for i, original in enumerate(batch.nodes):
        for label, rows in (
            ("original-pipeline-calibration", original.calibration.sample),
            ("original-state", original.state),
            ("changed-state", frozen_matrix(states[i].numpy())),
            ("changed-readout", frozen_matrix(readouts[i].numpy())),
        ):
            width = len(rows[0])
            start = min(column_start, width - 1)
            end = min(start + 32, width)
            nodes.append(
                {
                    "id": f"{i}-{label}",
                    "label": f"Node {i}: {label.replace('-', ' ')}",
                    "parents": [f"{p}-changed-state" for p in plans[i].parents]
                    if label.startswith("changed")
                    else [],
                    "formula": "Original fit retained; matched rows and innovations; no new fit",
                    "shape": [len(rows), width],
                    "column_indices": list(range(start, end)),
                    "values": [list(rows[row][start:end]) for row in indices],
                    "parameters": {
                        "scope": "fit-population"
                        if label == "original-pipeline-calibration"
                        else "matched-population",
                        "row_labels": list(indices),
                        "original_row_ids": list(indices),
                        "query_refit": False,
                    },
                }
            )
    return {
        "version": "generation-graph-v1",
        "kind": "matched_batch_intervention",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "nodes": nodes,
        "original_episode": json.loads(task.mechanism_json)["original_episode"],
        "query_refit": False,
    }
