"""Original-row ordered traces, with missing cells represented explicitly as null."""

import json
from collections.abc import Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.observation_sequence_decoding import observation_sequence_from_dict
from r0.modules.priors.lib.observation_sequence_evaluation import evaluate_observation_sequence
from r0.modules.priors.lib.observation_sequence_output import (
    restore_sequence_buffers,
    validate_observation_sequence,
)
from r0.modules.priors.lib.observed_class_probabilities import observed_class_probabilities
from r0.modules.priors.lib.tabicl_task_validation import validate_tabicl_task
from r0.modules.priors.lib.training_task import TrainingTask


def _values(value: torch.Tensor) -> list[list[float | None]]:
    return [
        [None if torch.isnan(v) else float(v) for v in row] for row in value.reshape(len(value), -1)
    ]


def explain_observation_sequence(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generation_graph import explain_generation

    if (
        not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or type(column_start) is not int
        or not 0 <= column_start <= 4095
    ):
        raise ValueError(
            "ordered observation inspection requires bounded original rows and columns"
        )
    cap = limits or CausalLimits()
    validate_observation_sequence(task, limits=cap)
    assert task.observation_truth is not None
    record = json.loads(task.observation_truth.record_json)
    sequence = observation_sequence_from_dict(record["sequence"], limits=cap)
    source = restore_sequence_buffers(task)
    original = json.loads(source.recipe_json)
    from r0.modules.priors.lib.generate import generate_task, recipe_from_dict

    rebuilt = generate_task(
        recipe_from_dict(original["recipe"], limits=cap),
        seed=original["seed"],
        task_id=original["task_id"],
    )
    implementation = json.loads(rebuilt.recipe_json)["execution"]["implementation"]
    if original["recipe"].get("version") == "direct-forest-task-realized-r0-v1":
        from r0.modules.priors.lib.direct_forest_inspection import validate_direct_forest_task

        validate_direct_forest_task(source, rebuilt)
    else:
        validate_tabicl_task(source, rebuilt, implementation)
    graph = explain_generation(
        source, indices, component=component, column_start=column_start, limits=cap
    )
    nodes = graph["nodes"]
    for node in nodes:
        node["id"] = "source-" + node["id"]
        node["parents"] = ["source-" + parent for parent in node["parents"]]
    trace: list[tuple[torch.Tensor, torch.Tensor]] = []
    provenance = record["latent_provenance"]
    latent = task.observation_truth.driver if provenance is not None else None
    final, receipts = evaluate_observation_sequence(
        source,
        sequence,
        seed=record["seed"],
        source_seed=original["seed"],
        task_id=original["task_id"],
        latent=latent,
        latent_provenance=provenance,
        trace=trace,
        trace_indices=tuple(indices),
    )
    start = min(column_start, task.inputs.shape[1] - 1)
    stop = min(start + 32, task.inputs.shape[1])
    for i, ((features, targets), receipt) in enumerate(zip(trace, receipts, strict=True)):
        nodes.append(
            {
                "id": f"observation-stage-{i}",
                "label": f"Observation {i}: {receipt['kind']}",
                "parents": [f"observation-stage-{i - 1}"] if i else ["source-inputs"],
                "formula": "ordered observation on current buffers; null means missing",
                "shape": list(features.shape),
                "column_indices": list(range(start, stop)),
                "values": _values(features[:, start:stop]),
                "parameters": {
                    "kind": receipt["kind"],
                    "index": i,
                    "input_binding": receipt["input_binding"],
                    "output_binding": receipt["output_binding"],
                    "schema_before": receipt["schema_before"],
                    "schema_after": receipt["schema_after"],
                    "targets": _values(targets),
                    **(
                        {"projection": receipt["fit"]}
                        if receipt["kind"] == "column-projection"
                        else {}
                    ),
                },
            }
        )
    return {
        **graph,
        "kind": "observation_sequence",
        "episode_id": task.episode_id,
        "signal_max_error": float(
            (source.scores[list(indices)] - rebuilt.scores[list(indices)]).abs().max()
        ),
        "target_max_error": float(
            (task.targets[list(indices)] - final.targets[list(indices)]).abs().max()
        ),
        "nodes": nodes,
        "observed_class_probabilities": observed_class_probabilities(
            task, source, sequence, indices, limits=cap
        ),
    }
