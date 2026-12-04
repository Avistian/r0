"""Frozen full-mechanism archives execute without fitting new mechanisms."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.causal_intervention_generation import generate_intervened
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.full_hyperprior_intervention import FullHyperpriorInterventionRecipe
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.joint_function_decoding import decode_function_prior
from r0.modules.priors.lib.joint_function_realization_decoding import (
    joint_function_realization_from_dict,
)
from r0.modules.priors.lib.joint_registry_decoding import joint_operation_registry_from_dict
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def full_hyperprior_from_dict(
    data: object, *, limits: CausalLimits
) -> FullHyperpriorInterventionRecipe:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, FullHyperpriorInterventionRecipe)
    fields["base"] = functional_recipe_from_dict(fields["base"], limits=limits)
    fields["priors"] = tuple(
        decode_function_prior(p) for p in fitted_array(fields["priors"], limits.nodes)
    )
    fields["selected"] = tuple(fitted_array(fields["selected"], limits.nodes))
    registries = tuple(
        joint_operation_registry_from_dict(raw, limits=limits)
        for raw in fitted_array(fields["registries"], limits.nodes)
    )
    fields["registries"] = registries
    raw_realizations = fitted_array(fields["realizations"], limits.nodes)
    if len(raw_realizations) != len(registries):
        raise ValueError("full hyperprior realizations require one owned registry each")
    fields["realizations"] = tuple(
        joint_function_realization_from_dict(raw, decisions=registry.decisions, limits=limits)
        for raw, registry in zip(raw_realizations, registries, strict=True)
    )
    fields["raw"] = tuple(
        tuple(decode_fitted_raw_draw(draw) for draw in fitted_array(node_raw, limits.parameters))
        for node_raw in fitted_array(fields["raw"], limits.nodes)
    )
    return FullHyperpriorInterventionRecipe(**fields)


def generate_full_hyperprior(
    recipe: FullHyperpriorInterventionRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    recipe.__post_init__()
    task = generate_intervened(recipe.runtime, seed=seed, task_id=task_id, device=device)
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source_config = asdict(recipe)
    source_config["base"]["task"] = {
        k: v for k, v in source_config["base"]["task"].items() if k not in ("context_rows", "split")
    }
    source = record_fingerprint((source_config, seed, task_id))
    card = {
        "family": "full_hyperprior_intervention",
        "selected": recipe.selected,
        "full_function_prior_resampled": True,
        "calibration_law": recipe.calibration_law,
        "distribution_attribution": "caller-declared r0 laws; TAFFY hyperpriors unspecified",
        "intervention": json.loads(task.mechanism_json),
    }
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.context_rows, recipe.task.split)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
