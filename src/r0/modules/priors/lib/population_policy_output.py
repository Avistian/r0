"""Strict complete-context replay and task output for row-owned sampled policies."""

import json
from dataclasses import asdict, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.population_policy_records import SOURCE_TYPES, SampledPopulationPolicy
from r0.modules.priors.lib.population_policy_sampling import sample_population_intervention_policy
from r0.modules.priors.lib.recursive_population_decoding import complete_population_record
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
    typed_request_metadata,
)


def population_policy_from_dict(data: Any, *, limits: CausalLimits) -> SampledPopulationPolicy:
    from r0.modules.priors.lib.generate import recipe_from_dict

    admit_function_metadata(data, limits)
    raw = complete_population_record(data, SampledPopulationPolicy)
    if (
        raw["version"] != "sampled-row-population-policy-r0-v1"
        or type(raw["initial"]) not in (tuple, list)
        or len(raw["initial"]) != 3
    ):
        raise ValueError("Population policy requires exact version and three initial snapshots")
    typed_request_metadata(raw["request"], limits=limits)
    source = recipe_from_dict(raw["source"], limits=limits)
    if not isinstance(source, SOURCE_TYPES):
        raise ValueError("Unsupported population policy source lifecycle")
    request = typed_intervention_policy_request_from_dict(raw["request"], limits=limits)
    streams = [
        GeneratorSnapshot(**complete_population_record(s, GeneratorSnapshot)).restore(
            byte_limit=request.raw_limits.state_bytes
        )
        for s in raw["initial"]
    ]
    result = sample_population_intervention_policy(
        source, request, selection_rng=streams[0], value_rng=streams[1], calibration_rng=streams[2]
    )
    if not construction_matches(result, data):
        raise ValueError("Population policy differs from complete source-bound replay")
    return result


def generate_population_policy(
    recipe: SampledPopulationPolicy, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    from r0.modules.priors.lib.generate import generate_task

    if (
        device != "cpu"
        or any(type(v) is not int for v in (seed, task_id))
        or (seed, task_id) != (recipe.original.seed, recipe.original.task_id)
    ):
        raise ValueError("Population policy requires original complete row identity and CPU replay")
    valid = population_policy_from_dict(asdict(recipe), limits=recipe.limits)
    task = generate_task(valid.runtime, seed=seed, task_id=task_id)
    config = asdict(valid)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = valid.version
    source = record_fingerprint((config, seed, task_id))
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, valid.task.split, valid.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(
            {
                "family": "sampled_row_population_policy",
                "version": valid.version,
                "original": json.loads(task.mechanism_json),
                "selected": list(valid.selected),
                "bounds": [asdict(b) for b in valid.bounds],
                "source_fingerprint": valid.source_fingerprint,
                "bounds_lifecycle": "complete-original-row-population"
                if valid.bounds
                else "not-used",
                "query_fit": False,
                "notice": (
                    "Retained row-owned forests and baseline target calibration; "
                    "authored-node soft edits are not forest refits."
                ),
            }
        ),
    )
