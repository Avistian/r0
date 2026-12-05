"""Inspect validated observation outcomes after the original structural trace."""

import json
from collections.abc import Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.inspection_admission import validate_inspection_rows
from r0.modules.priors.lib.inspection_preview import preview_parameters
from r0.modules.priors.lib.observation_restore import restore_observation_source
from r0.modules.priors.lib.training_task import TrainingTask


def explain_missing_observation(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generation_graph import explain_generation

    validate_inspection_rows(task, indices, column_start)
    source = restore_observation_source(task)  # Replays and validates every observation stage.
    graph = explain_generation(
        source, indices, component=component, column_start=column_start, limits=limits
    )
    nodes = graph["nodes"]
    for node in nodes:
        node["id"] = "source-" + node["id"]
        node["parents"] = ["source-" + parent for parent in node["parents"]]
    assert task.observation_truth is not None
    assert task.missing_mask is not None
    start = min(column_start, task.inputs.shape[1] - 1)
    stop = min(start + 32, task.inputs.shape[1])
    record = json.loads(task.observation_truth.record_json)
    # These are replay/custody nodes, not additional structural causal edges.
    # In particular MCAR probabilities must not be shown as caused by the target.
    for name, label, value, parents in (
        ("observation-source-inputs", "Retained source inputs", source.inputs, []),
        (
            "observation-probabilities",
            "Missingness probabilities",
            task.observation_truth.probabilities,
            [],
        ),
        (
            "observation-mask",
            "Realized missingness mask",
            task.missing_mask.to(torch.float64),
            ["observation-probabilities"],
        ),
        (
            "observed-inputs",
            "Observed inputs",
            task.inputs,
            ["observation-source-inputs", "observation-mask"],
        ),
    ):
        selected = value[list(indices), start:stop]
        nodes.append(
            {
                "id": name,
                "label": label,
                "parents": parents,
                "formula": "validated observation replay; null means missing",
                "shape": [len(indices), value.shape[1]],
                "column_indices": list(range(start, stop)),
                "values": [[None if torch.isnan(v) else float(v) for v in row] for row in selected],
                "parameters": {"observation": preview_parameters(record)},
            }
        )
    return {
        **graph,
        "kind": "missing_observation",
        "episode_id": task.episode_id,
        "nodes": nodes,
        "observed_targets": [float(task.targets[i]) for i in indices],
    }
