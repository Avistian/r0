"""Matched task output keeps original target draws, splits and fitted calibration."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.batch_graph_task import preflight_batch_generation
from r0.modules.priors.lib.batch_intervention_decoding import batch_intervention_from_dict
from r0.modules.priors.lib.batch_intervention_evaluation import evaluate_batch_intervention
from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.targets import adapt_targets
from r0.modules.priors.lib.training_task import TrainingTask


def generate_batch_intervention(
    recipe: BatchGraphIntervention, *, seed: int, task_id: int, device: str = "cpu"
):
    from r0.modules.priors.lib.generate import generate_task

    preflight_batch_generation(asdict(recipe.source), seed=seed, task_id=task_id, device=device)
    valid = batch_intervention_from_dict(asdict(recipe), limits=recipe.limits)
    original = generate_task(valid.source, seed=seed, task_id=task_id)
    inputs, scores, targets, probabilities, _, _ = evaluate_batch_intervention(valid)
    if targets is None:
        targets, probabilities, _ = adapt_targets(
            valid.task,
            scores,
            noise_rng=functional_rng(seed, task_id, "batch-graph-task-v1", "noise"),
            label_rng=functional_rng(seed, task_id, "batch-graph-task-v1", "labels"),
        )
    record = json.loads(original.recipe_json)
    record["recipe"] = asdict(valid)
    record["execution"]["implementation"] = valid.version
    source_id = record_fingerprint((asdict(valid), seed, task_id))
    card = {
        "family": "matched_batch_intervention",
        "version": valid.version,
        "original_episode": original.episode_id,
        "query_refit": False,
        "population": "original retained rows and innovations",
        "calibration": "original function, pipeline and converter fits retained",
        "capture_stage": "original pre-noise captures; hard changes at final state/readout",
        "original": json.loads(original.mechanism_json),
    }
    return replace(
        original,
        inputs=inputs,
        scores=scores,
        targets=targets,
        probabilities=probabilities,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, valid.task.split, valid.task.context_rows)),
    )


def validate_batch_intervention_task(task: TrainingTask, *, limits: CausalLimits):
    raw = population_task_record(task)
    preflight_batch_generation(raw["recipe"]["source"], seed=raw["seed"], task_id=raw["task_id"])
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("matched batch policy cannot add an observation envelope")
    recipe = batch_intervention_from_dict(raw["recipe"], limits=limits)
    expected = generate_batch_intervention(recipe, seed=raw["seed"], task_id=raw["task_id"])
    validate_population_task(task, expected, raw)
    return recipe
