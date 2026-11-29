"""Address-bound noncausal SCM transport and replay without backend refitting."""

import json
from dataclasses import asdict, fields, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_class_count import tabicl_class_count_from_dict
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP
from r0.modules.priors.lib.tabicl_converted_output import (
    generate_tabicl_converted_mlp,
    tabicl_converted_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_fixed_mlp import TabICLFixedMLPRequest
from r0.modules.priors.lib.tabicl_fixed_output import tabicl_fixed_request_from_dict
from r0.modules.priors.lib.tabicl_fixed_scm import TabICLAddressedSCM, TabICLFixedSCMRequest
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.tabicl_subgroup_tree_output import (
    generate_tabicl_subgroup_tree,
    tabicl_subgroup_tree_from_dict,
)
from r0.modules.priors.lib.training_task import TrainingTask

_DEFAULT = CausalLimits()


def tabicl_fixed_scm_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLFixedSCMRequest:
    admit_function_metadata(data, limits)
    values = gp_fields(data, TabICLFixedSCMRequest)
    if values["version"] != "tabicl-fixed-shape-noncausal-scm-request-r0-v1":
        raise ValueError("unknown fixed SCM request version")
    authored = {key: value for key, value in values.items() if key != "mechanism_policy"}
    authored["version"] = "tabicl-fixed-shape-mlp-request-r0-v1"
    common = tabicl_fixed_request_from_dict(authored, limits=limits)
    return TabICLFixedSCMRequest(
        **{
            f.name: getattr(common, f.name)
            for f in fields(TabICLFixedMLPRequest)
            if f.name != "version"
        },
        mechanism_policy=values["mechanism_policy"],
    )


def tabicl_addressed_scm_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLAddressedSCM:
    admit_function_metadata(data, limits)
    try:
        values = gp_fields(data, TabICLAddressedSCM)
        if values["version"] != "tabicl-addressed-noncausal-scm-r0-v1":
            raise ValueError("unknown addressed SCM version")
        values["request"] = tabicl_fixed_scm_request_from_dict(values["request"], limits=limits)
        values["class_count"] = tabicl_class_count_from_dict(values["class_count"], limits=limits)
        version = values["recipe"].get("version")
        if version == "tabicl-subgroup-tree-v1":
            values["recipe"] = tabicl_subgroup_tree_from_dict(values["recipe"], limits=limits)
        elif version == "tabicl-converted-mlp-v1":
            values["recipe"] = tabicl_converted_mlp_from_dict(values["recipe"], limits=limits)
        else:
            raise ValueError("unknown addressed SCM inner family")
        return TabICLAddressedSCM(**values)
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed addressed SCM archive") from error


def generate_scm_inner(
    recipe: TabICLConvertedMLP | TabICLSubgroupTree, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if isinstance(recipe, TabICLSubgroupTree):
        return generate_tabicl_subgroup_tree(recipe, seed=seed, task_id=task_id, device=device)
    return generate_tabicl_converted_mlp(recipe, seed=seed, task_id=task_id, device=device)


def generate_tabicl_addressed_scm(
    recipe: TabICLAddressedSCM, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if (
        type(seed) is not int
        or type(task_id) is not int
        or (seed, task_id) != (recipe.episode_seed, recipe.task_id)
    ):
        raise ValueError("addressed SCM requires retained global task identity")
    recipe.validate_custody()
    task = generate_scm_inner(recipe.recipe, seed=seed, task_id=task_id, device=device)
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    card = {
        "version": recipe.version,
        "family": "tabicl_addressed_scm",
        "mechanism": recipe.mechanism,
        "mechanism_policy": recipe.request.mechanism_policy,
        "logical_coordinates": recipe.address.coordinates,
        "group_id": recipe.address.group_id,
        "qualification": (
            "r0 logical addressing and fixed shapes; source subgroup 70/30 when mixed; "
            "noncausal MLP restriction; actual-table tree roots; "
            "no source split repair or retries"
        ),
        "converted": json.loads(task.mechanism_json),
    }
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.split, recipe.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
