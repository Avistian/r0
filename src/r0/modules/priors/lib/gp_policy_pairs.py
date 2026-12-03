"""Before/after comparisons preserve the sampled policy and complete GP source."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_column_decoding import gp_payload_equal
from r0.modules.priors.lib.gp_policy_decoding import gp_policy_from_dict
from r0.modules.priors.lib.gp_policy_inspection import validate_gp_policy_task
from r0.modules.priors.lib.gp_policy_output import generate_gp_policy
from r0.modules.priors.lib.gp_policy_records import SampledGPRootPolicy
from r0.modules.priors.lib.gp_root_intervention_output import generate_gp_root_intervention
from r0.modules.priors.lib.gp_root_intervention_pairs import compare_gp_root_pair
from r0.modules.priors.lib.gp_root_task_validation import gp_root_task_record
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_gp_policy_pair(recipe: SampledGPRootPolicy):
    from r0.modules.priors.lib.generate import generate_task
    from r0.modules.priors.lib.pairs import TaskPair

    valid = gp_policy_from_dict(asdict(recipe), limits=recipe.limits)
    seed, task_id = valid.original.source.seed, valid.original.source.task_id
    before = generate_task(valid.source, seed=seed, task_id=task_id)
    after = generate_gp_policy(valid, seed=seed, task_id=task_id)
    return TaskPair(
        before, after, encode(compare_gp_policy_pair(before, after, limits=valid.limits))
    )


def compare_gp_policy_pair(
    before: TrainingTask, after: TrainingTask, *, limits: CausalLimits | None = None
) -> dict[str, Any]:
    cap = limits or CausalLimits()
    recipe = validate_gp_policy_task(after, limits=cap)
    original = gp_root_task_record(before)
    if not gp_payload_equal(original["recipe"], asdict(recipe.source)):
        raise ValueError("GP policy comparison requires its complete original source")
    record = gp_root_task_record(after)
    underlying = generate_gp_root_intervention(
        recipe.runtime, seed=record["seed"], task_id=record["task_id"]
    )
    card = compare_gp_root_pair(before, underlying, limits=cap)
    return {
        **card,
        "version": "sampled-gp-policy-pair-v1",
        "pair_id": record_fingerprint(
            ("sampled-gp-policy-pair-v1", before.episode_id, after.episode_id)
        ),
        "selected": list(recipe.selected),
        "policy_kind": recipe.request.kind,
        "bounds_lifecycle": recipe.request.bounds_lifecycle,
        "reference_population_id": (
            None if recipe.reference is None else recipe.reference.population.population_id
        ),
    }
