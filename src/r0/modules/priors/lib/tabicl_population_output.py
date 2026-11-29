"""Strict decoding and identity-bound emission of retained TabICL MLP tables."""

import json
from dataclasses import asdict, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.network_innovation_decoding import decode_innovation_plan
from r0.modules.priors.lib.network_recipe import network_recipe_from_dict
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.source_root_batch import source_root_batch_reference_from_dict
from r0.modules.priors.lib.source_root_profile_decoding import sampled_source_root_profile_from_dict
from r0.modules.priors.lib.tabicl_activation_choice import TabICLActivationChoice
from r0.modules.priors.lib.tabicl_population_network import (
    TabICLActivationOptions,
    TabICLPopulationNetwork,
)
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_population_network_from_dict(
    data: dict[str, Any], *, limits: CausalLimits
) -> TabICLPopulationNetwork:
    admit_function_metadata(data, limits)
    try:
        fields = fitted_object(data, TabICLPopulationNetwork)
        source = network_recipe_from_dict(fields["source"], limits=limits)
        fields["source"] = source
        fields["plan"] = decode_innovation_plan(fields["plan"])
        fields["roots"] = sampled_source_root_profile_from_dict(fields["roots"], limits=limits)
        fields["options"] = TabICLActivationOptions(
            **fitted_object(fields["options"], TabICLActivationOptions)
        )
        if fields["choice"] is not None:
            choice = fitted_object(fields["choice"], TabICLActivationChoice)
            choice["logits"] = fitted_array(choice["logits"], 56)
            fields["choice"] = TabICLActivationChoice(**choice)
        fields["values"] = tuple(
            fitted_array(row, source.function.input_width)
            for row in fitted_array(fields["values"], source.task.rows)
        )
        fields["batch"] = source_root_batch_reference_from_dict(fields["batch"])
        fields["root_raw"] = tuple(
            decode_fitted_raw_draw(r)
            for r in fitted_array(fields["root_raw"], source.function.input_width)
        )
        for key in ("initial_rng", "final_rng"):
            fields[key] = tuple(
                GeneratorSnapshot(**fitted_object(r, GeneratorSnapshot))
                for r in fitted_array(fields[key], 2)
            )
        fields["base"] = functional_recipe_from_dict(fields["base"], limits=limits)
        return TabICLPopulationNetwork(**fields)
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed TabICL population network archive") from error


def generate_tabicl_population_network(
    recipe: TabICLPopulationNetwork, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    recipe.validate_custody()
    return emit_validated_tabicl_population(recipe, seed=seed, task_id=task_id, device=device)


def emit_validated_tabicl_population(
    recipe: TabICLPopulationNetwork, *, seed: int, task_id: int, device: str
) -> TrainingTask:
    """Internal emission after this operation has validated population custody."""
    if any(type(v) is not int for v in (seed, task_id)) or (seed, task_id) != (
        recipe.seed,
        recipe.task_id,
    ):
        raise ValueError("TabICL population network requires its retained table identity")
    task = generate_functional_causal(
        recipe.base, seed=seed, task_id=task_id, device=device, root_populations=recipe.context()
    )
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    card = {
        "version": recipe.version,
        "family": "tabicl_population_network",
        "population_id": recipe.context().population_id,
        "calibration": "actual first table, including upstream innovations",
        "qualification": "caller-supplied network; source architecture/group prior not implied",
        "runtime": json.loads(task.mechanism_json),
    }
    source_id = record_fingerprint((config, seed, task_id))
    return replace(
        task,
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, recipe.task.split, recipe.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
