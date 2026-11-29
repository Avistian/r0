"""Address-preserving emission and strict decoding of fresh MLP recipes."""

import json
from dataclasses import asdict, fields, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_class_count import tabicl_class_count_from_dict
from r0.modules.priors.lib.tabicl_converted_output import (
    emit_validated_tabicl_conversion,
    tabicl_converted_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_fixed_mlp import TabICLAddressedMLP, TabICLFixedMLPRequest
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions
from r0.modules.priors.lib.tabicl_scalar_output import emit_validated_tabicl_scalar
from r0.modules.priors.lib.training_task import TrainingTask


def tabicl_fixed_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits
) -> TabICLFixedMLPRequest:
    admit_function_metadata(data, limits)
    values = fitted_object(data, TabICLFixedMLPRequest)
    declared = CausalLimits(**fitted_object(values["limits"], CausalLimits))
    if any(getattr(declared, f.name) > getattr(limits, f.name) for f in fields(limits)):
        raise ValueError("fixed MLP request declared limits exceed caller limits")
    values["limits"] = declared
    values["raw_limits"] = RawDrawLimits(**fitted_object(values["raw_limits"], RawDrawLimits))
    values["addressing"] = TabICLAddressing(**fitted_object(values["addressing"], TabICLAddressing))
    values["activation_options"] = TabICLActivationOptions(
        **fitted_object(values["activation_options"], TabICLActivationOptions)
    )
    task = fitted_object(values["task"], LinearRecipe)
    task["class_offsets"] = fitted_array(task.get("class_offsets", ()), 100)
    values["task"] = LinearRecipe(**task)
    return TabICLFixedMLPRequest(**values)


def tabicl_addressed_mlp_from_dict(
    data: dict[str, Any], *, limits: CausalLimits
) -> TabICLAddressedMLP:
    admit_function_metadata(data, limits)
    values = fitted_object(data, TabICLAddressedMLP)
    values["request"] = tabicl_fixed_request_from_dict(values["request"], limits=limits)
    values["class_count"] = tabicl_class_count_from_dict(values["class_count"], limits=limits)
    values["recipe"] = tabicl_converted_mlp_from_dict(values["recipe"], limits=limits)
    return TabICLAddressedMLP(**values)


def generate_tabicl_addressed_mlp(
    recipe: TabICLAddressedMLP, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if (
        type(seed) is not int
        or type(task_id) is not int
        or (seed, task_id) != (recipe.episode_seed, recipe.task_id)
    ):
        raise ValueError("addressed MLP requires its retained global task identity")
    original = recipe.validated_source_task()
    if device != "cpu":
        original = emit_validated_tabicl_scalar(
            recipe.recipe.source, seed=seed, task_id=task_id, device=device
        )
    task = emit_validated_tabicl_conversion(
        recipe.recipe, original, seed=seed, task_id=task_id, device=device
    )
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    card = {
        "version": recipe.version,
        "family": "tabicl_addressed_mlp",
        "logical_coordinates": recipe.address.coordinates,
        "group_id": recipe.address.group_id,
        "qualification": "r0 addressing; fixed table shapes; source pure-MLP policy",
        "converted": json.loads(task.mechanism_json),
    }
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.split, recipe.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
