"""Generate and inspect frozen diversity-selected functional observation channels."""

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.diverse_observation import DiverseObservationRecipe
from r0.modules.priors.lib.diverse_observation_decoding import diverse_observation_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.hyperprior_task_validation import validate_hyperprior_task
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_diverse_observations(
    graph: DiverseObservationRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    task = generate_functional_causal(graph.runtime, seed=seed, task_id=task_id, device=device)
    record, card = json.loads(task.recipe_json), json.loads(task.mechanism_json)
    record["recipe"] = asdict(graph)
    record["execution"]["implementation"] = graph.version
    card.update(
        diversity_selection=asdict(graph.selection),
        selection_plan=asdict(graph.plan),
        selection_roles=graph.roles,
        selection_calibration=graph.calibration_mode,
    )
    identity = record_fingerprint((task.source_task_id, asdict(graph)))
    return replace(
        task,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        source_task_id=identity,
        episode_id=record_fingerprint(
            (identity, graph.source.task.split, graph.source.task.context_rows)
        ),
    )


def diverse_observation_trace(
    task: TrainingTask, indices: Sequence[int], *, limits: CausalLimits, column_start: int = 0
) -> dict[str, Any]:
    from r0.modules.priors.lib.generation_graph import explain_generation

    record = json.loads(task.recipe_json)
    graph = diverse_observation_from_dict(record["recipe"], limits=limits)
    validate_hyperprior_task(task, record, limits=limits)
    child = generate_functional_causal(
        graph.runtime, seed=record["seed"], task_id=record["task_id"]
    )
    result = explain_generation(child, indices, limits=limits, column_start=column_start)
    result.update(
        episode_id=task.episode_id,
        diversity_selection=asdict(graph.selection),
        selection_plan=asdict(graph.plan),
        selection_roles=graph.roles,
        selection_calibration=graph.calibration_mode,
    )
    return result
