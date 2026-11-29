"""Public generation and original-row inspection retain shared fit population custody."""

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.hyperprior_task_validation import validate_hyperprior_task
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.shared_fit_decoding import shared_population_graph_from_dict
from r0.modules.priors.lib.shared_fit_graph import SharedPopulationGraph
from r0.modules.priors.lib.training_task import TrainingTask


def generate_shared_population(
    graph: SharedPopulationGraph, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    task = generate_functional_causal(graph.runtime, seed=seed, task_id=task_id, device=device)
    record, card = json.loads(task.recipe_json), json.loads(task.mechanism_json)
    record["recipe"] = asdict(graph)
    record["execution"]["implementation"] = graph.version
    card.update(
        construction_version=graph.version,
        shared_population_identity=graph.population.identity,
        outer_fit_resampling=asdict(graph.resampling),
        shared_fit_nodes=tuple(f.node for f in graph.fits),
    )
    source = record_fingerprint((task.source_task_id, asdict(graph)))
    return replace(
        task,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        source_task_id=source,
        episode_id=record_fingerprint(
            (source, graph.source.task.split, graph.source.task.context_rows)
        ),
    )


def shared_population_trace(
    task: TrainingTask, indices: Sequence[int], *, limits: CausalLimits, column_start: int = 0
) -> dict[str, Any]:
    from r0.modules.priors.lib.generation_graph import explain_generation

    record = json.loads(task.recipe_json)
    graph = shared_population_graph_from_dict(record["recipe"], limits=limits)
    validate_hyperprior_task(task, record, limits=limits)
    child = generate_functional_causal(
        graph.runtime, seed=record["seed"], task_id=record["task_id"]
    )
    result = explain_generation(child, indices, limits=limits, column_start=column_start)
    result.update(
        episode_id=task.episode_id,
        shared_population_identity=graph.population.identity,
        outer_fit_resampling=asdict(graph.resampling),
        shared_fit_nodes=tuple(f.node for f in graph.fits),
    )
    return result
