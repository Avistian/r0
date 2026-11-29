"""Preserve Gamma cardinality construction in task identity and selected-row traces."""

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gamma_converted import GammaConvertedGraph
from r0.modules.priors.lib.gamma_converted_decoding import gamma_converted_from_dict
from r0.modules.priors.lib.gamma_task_validation import validate_gamma_task
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.sampled_converted_output import generate_sampled_converted
from r0.modules.priors.lib.training_task import TrainingTask


def generate_gamma_converted(
    graph: GammaConvertedGraph, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    graph = gamma_converted_from_dict(asdict(graph), limits=graph.request.template.limits)
    task = generate_sampled_converted(graph.graph, seed=seed, task_id=task_id, device=device)
    record, card = json.loads(task.recipe_json), json.loads(task.mechanism_json)
    record["recipe"] = asdict(graph)
    record["execution"]["implementation"] = graph.version
    # The child source identity already excludes episode resplits. The parent
    # template must do the same while retaining every other request and raw draw.
    request = asdict(graph.request)
    for key in ("context_rows", "split"):
        request["template"].pop(key)
    source = record_fingerprint((task.source_task_id, request, asdict(graph)["cardinalities"]))
    card.update(
        construction_version=graph.version,
        cardinalities=[c.count for c in graph.cardinalities],
        cardinality_receipt=record_fingerprint(asdict(graph)["cardinalities"]),
        source_profile="rounded Gamma counts; explicit r0 rounding and converter composition",
    )
    return replace(
        task,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        source_task_id=source,
        episode_id=record_fingerprint((source, graph.task.split, graph.task.context_rows)),
    )


def gamma_converted_trace(
    task: TrainingTask, indices: Sequence[int], *, limits: CausalLimits, column_start: int = 0
) -> dict[str, Any]:
    from r0.modules.priors.lib.generation_graph import explain_generation

    record = json.loads(task.recipe_json)
    recipe = gamma_converted_from_dict(record["recipe"], limits=limits)
    validate_gamma_task(task, record, recipe, limits=limits)
    child = generate_sampled_converted(recipe.graph, seed=record["seed"], task_id=record["task_id"])
    result = explain_generation(child, indices, limits=limits, column_start=column_start)
    result["episode_id"] = task.episode_id
    result["cardinality_envelope"] = record_fingerprint(record["recipe"])
    result["cardinalities"] = [asdict(c) for c in recipe.cardinalities]
    return result
