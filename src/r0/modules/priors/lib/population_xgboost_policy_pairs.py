"""Compare retained-source tasks through their exactly bound fitted runtime."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.pairs import TaskPair
from r0.modules.priors.lib.population_task_semantics import population_task_record
from r0.modules.priors.lib.population_xgboost_policy_output import (
    generate_population_xgboost_policy,
    validate_population_xgboost_policy_task,
)
from r0.modules.priors.lib.population_xgboost_policy_records import SampledPopulationXGBoostPolicy
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_policy_output import (
    compare_typed_policy_pair,
    generate_typed_policy_task,
)
from r0.modules.priors.lib.xgboost_population_task import validate_xgboost_population_task


def generate_population_xgboost_policy_pair(
    recipe: SampledPopulationXGBoostPolicy,
    *,
    seed: int,
    task_id: int,
) -> TaskPair:
    from r0.modules.priors.lib.generate import generate_task

    before = generate_task(recipe.source, seed=seed, task_id=task_id)
    after = generate_population_xgboost_policy(recipe, seed=seed, task_id=task_id)
    return TaskPair(
        before,
        after,
        encode(compare_population_xgboost_policy_pair(before, after, limits=recipe.limits)),
    )


def compare_population_xgboost_policy_pair(
    before: TrainingTask,
    after: TrainingTask,
    *,
    limits: CausalLimits | None = None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generate import generate_task

    cap = limits or CausalLimits()
    recipe = validate_population_xgboost_policy_task(after, limits=cap)
    original = validate_xgboost_population_task(before, limits=cap)
    b, a = population_task_record(before), population_task_record(after)
    if (
        encode(asdict(original)) != encode(asdict(recipe.source))
        or any(b[key] != a[key] for key in ("seed", "task_id"))
        or before.missing_mask is not None
        or before.observation_truth is not None
    ):
        raise ValueError(
            "population XGBoost policy pair requires its exact source and row identity"
        )
    underlying_before = generate_task(original.runtime, seed=b["seed"], task_id=b["task_id"])
    underlying_after = generate_typed_policy_task(
        recipe.policy, seed=a["seed"], task_id=a["task_id"]
    )
    card = compare_typed_policy_pair(underlying_before, underlying_after, limits=cap)
    return {
        **card,
        "version": "sampled-population-xgboost-policy-pair-v1",
        "before_episode": before.episode_id,
        "after_episode": after.episode_id,
        "runtime_base_mechanism_identity": card["base_mechanism_identity"],
        "base_mechanism_identity": record_fingerprint(asdict(original)),
        "policy_source_task_id": after.source_task_id,
        "query_refit": False,
        "fitting_population": original.population,
        "fit_seed": original.fit_seed,
        "fit_task_id": original.fit_task_id,
    }
