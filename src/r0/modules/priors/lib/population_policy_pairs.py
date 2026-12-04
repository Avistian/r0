"""Source-bound policy comparisons retain the full original row population."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.population_policy_inspection import validate_population_policy_task
from r0.modules.priors.lib.population_task_semantics import population_task_record
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def compare_population_policy_pair(
    before: TrainingTask, after: TrainingTask, *, limits: CausalLimits | None = None
) -> dict[str, Any]:
    from r0.modules.priors.lib.causal_intervention_generation import compare_causal_pair
    from r0.modules.priors.lib.generate import generate_task

    cap = limits or CausalLimits()
    recipe = validate_population_policy_task(after, limits=cap)
    if encode(population_task_record(before)["recipe"]) != encode(asdict(recipe.source)):
        raise ValueError("Population policy comparison requires its complete original source")
    underlying = generate_task(
        recipe.runtime, seed=recipe.original.seed, task_id=recipe.original.task_id
    )
    card = compare_causal_pair(before, underlying, limits=cap)
    return {
        **card,
        "version": "sampled-row-population-policy-pair-v1",
        "after_episode": after.episode_id,
        "pair_id": record_fingerprint(
            ("sampled-row-population-policy-pair-v1", before.episode_id, after.episode_id)
        ),
        "selected": list(recipe.selected),
        "policy_kind": recipe.request.kind,
        "bounds_lifecycle": recipe.request.bounds_lifecycle,
        "source_fingerprint": recipe.source_fingerprint,
    }
