"""Ordinary task generation preserves sampled GP policy custody and frozen fits."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.gp_policy_decoding import gp_policy_from_dict
from r0.modules.priors.lib.gp_policy_records import SampledGPRootPolicy
from r0.modules.priors.lib.gp_root_intervention_output import generate_gp_root_intervention
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_gp_policy(
    recipe: SampledGPRootPolicy, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if (
        device != "cpu"
        or any(type(v) is not int for v in (seed, task_id))
        or (seed, task_id)
        != (
            recipe.original.source.seed,
            recipe.original.source.task_id,
        )
    ):
        raise ValueError("sampled GP policy requires exact original identity and CPU replay")
    valid = gp_policy_from_dict(asdict(recipe), limits=recipe.limits)
    task = generate_gp_root_intervention(valid.runtime, seed=seed, task_id=task_id)
    config = asdict(valid)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = valid.version
    identity = record_fingerprint((config, seed, task_id))
    return replace(
        task,
        recipe_json=encode(record),
        source_task_id=identity,
        episode_id=record_fingerprint((identity, valid.task.split, valid.task.context_rows)),
        mechanism_json=encode(
            {
                "family": "sampled_gp_policy",
                "version": valid.version,
                "original": json.loads(task.mechanism_json),
                "selected": valid.selected,
                "bounds": [asdict(b) for b in valid.bounds],
                "reference_population_id": None
                if valid.reference is None
                else valid.reference.population.population_id,
                "query_fit": False,
            }
        ),
    )
