"""Saved sampled batch policies retain their selection receipt and original fitting source."""

import json
from collections.abc import Sequence
from dataclasses import asdict, replace

from r0.modules.priors.lib.batch_graph_task import preflight_batch_generation
from r0.modules.priors.lib.batch_intervention_inspection import explain_batch_intervention
from r0.modules.priors.lib.batch_intervention_output import generate_batch_intervention
from r0.modules.priors.lib.batch_policy_decoding import batch_policy_from_dict
from r0.modules.priors.lib.batch_policy_records import SampledBatchPolicy
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def _bounds(recipe: SampledBatchPolicy):
    return [
        {
            "location": b.location,
            "reference_stage": b.reference_stage,
            "minimum": list(b.minimum),
            "maximum": list(b.maximum),
        }
        for b in recipe.bounds
    ]


def generate_sampled_batch_policy(
    recipe: SampledBatchPolicy, *, seed: int, task_id: int, device: str = "cpu"
):
    preflight_batch_generation(asdict(recipe.source), seed=seed, task_id=task_id, device=device)
    valid = batch_policy_from_dict(asdict(recipe), limits=recipe.limits)
    task = generate_batch_intervention(valid.runtime, seed=seed, task_id=task_id)
    record = json.loads(task.recipe_json)
    record["recipe"] = asdict(valid)
    record["execution"]["implementation"] = valid.version
    source_id = record_fingerprint((asdict(valid), seed, task_id))
    card = {
        "family": "sampled_batch_policy",
        "version": valid.version,
        "selected": list(valid.selected),
        "bounds": _bounds(valid),
        "query_refit": False,
        "original": json.loads(task.mechanism_json),
    }
    return replace(
        task,
        recipe_json=encode(record),
        mechanism_json=encode(card),
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, valid.task.split, valid.task.context_rows)),
    )


def validate_sampled_batch_task(task: TrainingTask, *, limits: CausalLimits):
    raw = population_task_record(task)
    preflight_batch_generation(
        raw["recipe"]["request"]["source"], seed=raw["seed"], task_id=raw["task_id"]
    )
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("sampled batch policy cannot add an observation envelope")
    recipe = batch_policy_from_dict(raw["recipe"], limits=limits)
    replay = generate_sampled_batch_policy(recipe, seed=raw["seed"], task_id=raw["task_id"])
    validate_population_task(task, replay, raw)
    return recipe


def generate_sampled_batch_policy_pair(recipe: SampledBatchPolicy, *, seed: int, task_id: int):
    from r0.modules.priors.lib.generate import generate_task
    from r0.modules.priors.lib.pairs import TaskPair

    before = generate_task(recipe.source, seed=seed, task_id=task_id)
    after = generate_sampled_batch_policy(recipe, seed=seed, task_id=task_id)
    return TaskPair(
        before, after, encode(compare_sampled_batch_pair(before, after, limits=recipe.limits))
    )


def compare_sampled_batch_pair(
    before: TrainingTask, after: TrainingTask, *, limits: CausalLimits | None = None
):
    cap = limits or CausalLimits()
    recipe = validate_sampled_batch_task(after, limits=cap)
    raw = population_task_record(after)
    inner = generate_batch_intervention(recipe.runtime, seed=raw["seed"], task_id=raw["task_id"])
    from r0.modules.priors.lib.batch_intervention_pairs import compare_batch_intervention_pair

    card = compare_batch_intervention_pair(before, inner, limits=cap)
    return {
        **card,
        "version": "sampled-batch-policy-pair-v1",
        "after_episode": after.episode_id,
        "selected": list(recipe.selected),
        "bounds": _bounds(recipe),
    }


def explain_sampled_batch_policy(
    task: TrainingTask,
    indices: Sequence[int],
    *,
    component: int | None = None,
    column_start: int = 0,
    limits: CausalLimits | None = None,
):
    cap = limits or CausalLimits()
    recipe = validate_sampled_batch_task(task, limits=cap)
    raw = population_task_record(task)
    inner = generate_batch_intervention(recipe.runtime, seed=raw["seed"], task_id=raw["task_id"])
    trace = explain_batch_intervention(
        inner, indices, component=component, column_start=column_start, limits=cap
    )
    return {
        **trace,
        "kind": "sampled_batch_policy",
        "episode_id": task.episode_id,
        "selected": list(recipe.selected),
        "bounds": _bounds(recipe),
    }
