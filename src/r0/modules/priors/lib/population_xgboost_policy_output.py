"""Identity-bound saved outputs preserve original actual-parent fitting custody."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.population_xgboost_policy_records import SampledPopulationXGBoostPolicy
from r0.modules.priors.lib.population_xgboost_policy_sampling import (
    population_xgboost_policy_from_dict,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_policy_output import generate_typed_policy_task
from r0.modules.priors.lib.xgboost_population_task import preflight_xgboost_population_generation


def generate_population_xgboost_policy(
    recipe: SampledPopulationXGBoostPolicy,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
) -> TrainingTask:
    preflight_xgboost_population_generation(
        asdict(recipe.source), seed=seed, task_id=task_id, device=device
    )
    valid = population_xgboost_policy_from_dict(asdict(recipe), limits=recipe.limits)
    task = generate_typed_policy_task(valid.policy, seed=seed, task_id=task_id, device=device)
    raw = json.loads(task.recipe_json)
    raw["recipe"] = asdict(valid)
    raw["execution"]["implementation"] = valid.version
    source_id = record_fingerprint((asdict(valid), seed, task_id))
    card = {
        "family": "sampled_population_xgboost_policy",
        "version": valid.version,
        "population": valid.source.population,
        "fit_seed": valid.source.fit_seed,
        "fit_task_id": valid.source.fit_task_id,
        "query_refit": False,
        "original": json.loads(task.mechanism_json),
        "notice": "Original fit and sampled parameters retained; exported edits are not refits.",
    }
    return replace(
        task,
        recipe_json=encode(raw),
        mechanism_json=encode(card),
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, valid.task.split, valid.task.context_rows)),
    )


def validate_population_xgboost_policy_task(task: TrainingTask, *, limits: CausalLimits):
    raw = population_task_record(task)
    source = raw["recipe"].get("source", {})
    preflight_xgboost_population_generation(source, seed=raw["seed"], task_id=raw["task_id"])
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("population XGBoost policy task cannot add an observation envelope")
    recipe = population_xgboost_policy_from_dict(raw["recipe"], limits=limits)
    expected = generate_population_xgboost_policy(recipe, seed=raw["seed"], task_id=raw["task_id"])
    validate_population_task(task, expected, raw)
    return recipe
