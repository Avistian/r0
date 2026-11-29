"""Generate and trace datasets while retaining edge-scale construction provenance."""

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.construction_identity import construction_identity
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.converted_output import generate_converted
from r0.modules.priors.lib.edge_innovation_sampling import (
    SampledEdgeInnovations,
    sampled_edge_innovations_from_dict,
)
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.hyperprior_task_validation import validate_hyperprior_task
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_edge_innovations(
    graph: SampledEdgeInnovations, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    graph.validate_replay()
    task = (
        generate_converted(graph.runtime, seed=seed, task_id=task_id, device=device)
        if isinstance(graph.runtime, ConvertedCausalRecipe)
        else generate_functional_causal(graph.runtime, seed=seed, task_id=task_id, device=device)
    )
    record, card = json.loads(task.recipe_json), json.loads(task.mechanism_json)
    record["recipe"] = asdict(graph)
    record["execution"]["implementation"] = graph.version
    source = record_fingerprint((task.source_task_id, asdict(graph.prior), asdict(graph.initial)))
    card.update(
        construction_version=graph.version,
        logical_nodes=graph.expansion.logical_nodes,
        edge_nodes=graph.expansion.edge_nodes,
        edge_scale_prior=asdict(graph.prior),
        edge_scales=graph.expansion.scales,
    )
    return replace(
        task,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        source_task_id=source,
        episode_id=record_fingerprint((source, graph.task.split, graph.task.context_rows)),
    )


def edge_innovation_trace(
    task: TrainingTask, indices: Sequence[int], *, limits: CausalLimits, column_start: int = 0
) -> dict[str, Any]:
    from r0.modules.priors.lib.generation_graph import explain_generation

    record = json.loads(task.recipe_json)
    graph = sampled_edge_innovations_from_dict(record["recipe"], limits=limits)
    if "construction_sampling" in record:
        receipt = record["construction_sampling"]
        if type(receipt) is not dict:
            raise ValueError("edge construction receipt must be an object")
        receipt = cast(dict[str, Any], receipt)
        if type(receipt.get("construction_seed")) is not int:
            raise ValueError("edge construction receipt requires integer seed")
        expected = construction_identity(
            {
                "topology": "edge-innovations",
                "source": asdict(graph.expansion.source),
                "prior": asdict(graph.prior),
            },
            construction_seed=receipt["construction_seed"],
            episode_seed=record["seed"],
            task_id=record["task_id"],
        )
        if json.dumps(receipt, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("edge per-task construction receipt differs")
        if graph.initial != snapshot_generator(np.random.default_rng(expected["derived_seed"])):
            raise ValueError("edge per-task construction stream differs")
        record = {k: v for k, v in record.items() if k != "construction_sampling"}
        task = replace(task, recipe_json=encode(record))
    validate_hyperprior_task(task, record, limits=limits)
    child = (
        generate_converted(graph.runtime, seed=record["seed"], task_id=record["task_id"])
        if isinstance(graph.runtime, ConvertedCausalRecipe)
        else generate_functional_causal(
            graph.runtime, seed=record["seed"], task_id=record["task_id"]
        )
    )
    result = explain_generation(child, indices, limits=limits, column_start=column_start)
    result["episode_id"] = task.episode_id
    result["edge_nodes"] = graph.expansion.edge_nodes
    result["logical_nodes"] = graph.expansion.logical_nodes
    result["edge_scale_prior"] = asdict(graph.prior)
    return result
