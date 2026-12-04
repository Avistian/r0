"""Bound cumulative execution to the retained fitted source and query identity."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.intervention_chain_output import generate_intervention_chain
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.population_xgboost_chain_records import (
    PopulationXGBoostInterventionChain,
    ordinary_chain,
)
from r0.modules.priors.lib.population_xgboost_chain_sampling import (
    population_xgboost_chain_from_dict,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.xgboost_population_task import preflight_xgboost_population_generation


def generate_population_xgboost_chain(
    recipe: PopulationXGBoostInterventionChain, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    preflight_xgboost_population_generation(
        asdict(recipe.source), seed=seed, task_id=task_id, device=device
    )
    valid = population_xgboost_chain_from_dict(asdict(recipe), limits=recipe.limits)
    task = generate_intervention_chain(
        ordinary_chain(valid), seed=seed, task_id=task_id, device=device
    )
    raw = json.loads(task.recipe_json)
    raw["recipe"] = asdict(valid)
    raw["execution"]["implementation"] = valid.version
    source_id = record_fingerprint((asdict(valid), seed, task_id))
    card = json.loads(task.mechanism_json)
    card["intervention_chain"]["origin_id"] = record_fingerprint(asdict(valid.source))
    card["intervention_chain"]["chain_id"] = valid.identity
    for metadata, step in zip(card["intervention_chain"]["steps"], valid.steps, strict=True):
        metadata["parent_id"] = step.parent_id
    card["population_xgboost_chain"] = {
        "chain_id": valid.identity,
        "source_id": record_fingerprint(asdict(valid.source)),
        "parent_id": valid.steps[-1].parent_id,
        "population": valid.source.population,
        "fit_seed": valid.source.fit_seed,
        "fit_task_id": valid.source.fit_task_id,
        "query_refit": False,
    }
    return replace(
        task,
        recipe_json=encode(raw),
        mechanism_json=encode(card),
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, valid.task.split, valid.task.context_rows)),
    )


def validate_population_xgboost_chain_task(task: TrainingTask, *, limits: CausalLimits):
    raw = population_task_record(task)
    preflight_xgboost_population_generation(
        raw["recipe"].get("source", {}), seed=raw["seed"], task_id=raw["task_id"]
    )
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("population XGBoost chain does not accept observation wrappers")
    recipe = population_xgboost_chain_from_dict(raw["recipe"], limits=limits)
    expected = generate_population_xgboost_chain(recipe, seed=raw["seed"], task_id=raw["task_id"])
    validate_population_task(task, expected, raw)
    return recipe
