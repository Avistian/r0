"""Strict dynamic-source archives and retained-table emission without tree refits."""

import json
from dataclasses import asdict, fields, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.tabicl_addressed_source import TabICLAddressedSource
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_causal_output import (
    generate_tabicl_causal_mlp,
    tabicl_causal_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_class_count import tabicl_class_count_from_dict
from r0.modules.priors.lib.tabicl_converted_output import (
    generate_tabicl_converted_mlp,
    tabicl_converted_mlp_from_dict,
)
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions
from r0.modules.priors.lib.tabicl_shape_decoding import tabicl_shape_from_dict
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_source_binding import (
    SourceInner,
    source_conversion,
    source_subgroup,
)
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.tabicl_subgroup_tree_output import (
    generate_tabicl_subgroup_tree,
    tabicl_subgroup_tree_from_dict,
)
from r0.modules.priors.lib.training_task import TrainingTask

_DEFAULT = CausalLimits()


def tabicl_source_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLSourceRequest:
    admit_function_metadata(data, limits)
    values = gp_fields(data, TabICLSourceRequest)
    declared = CausalLimits(**gp_fields(values["limits"], CausalLimits))
    if any(getattr(declared, f.name) > getattr(limits, f.name) for f in fields(limits)):
        raise ValueError("source request exceeds caller limits")
    values["limits"] = declared
    values["raw_limits"] = RawDrawLimits(**gp_fields(values["raw_limits"], RawDrawLimits))
    values["addressing"] = TabICLAddressing(**gp_fields(values["addressing"], TabICLAddressing))
    values["activation_options"] = TabICLActivationOptions(
        **gp_fields(values["activation_options"], TabICLActivationOptions)
    )
    shapes = gp_fields(
        values["shape_options"],
        TabICLShapeOptions,
        versions=("tabicl-9530bd6-shape-options-v1", "tabicl-9530bd6-shape-large-rows-v1"),
    )
    shapes["raw_limits"] = RawDrawLimits(**gp_fields(shapes["raw_limits"], RawDrawLimits))
    values["shape_options"] = TabICLShapeOptions(**shapes)
    return TabICLSourceRequest(**values)


def tabicl_addressed_source_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLAddressedSource:
    admit_function_metadata(data, limits)
    try:
        values = gp_fields(data, TabICLAddressedSource)
        if values["version"] != "tabicl-addressed-source-r0-v1":
            raise ValueError("unknown addressed source version")
        request = tabicl_source_request_from_dict(values["request"], limits=limits)
        shape = tabicl_shape_from_dict(values["shape"], limits=limits)
        classes = tabicl_class_count_from_dict(values["class_count"], limits=limits)
        address = request.addressing.address(values["task_id"], episode_seed=values["episode_seed"])
        if shape.options != request.shape_options or shape.address != address:
            raise ValueError("source shape differs from request address")
        options = source_conversion(request, shape, classes, source_subgroup(request, address))
        version = values["inner"].get("version")
        if version == "tabicl-subgroup-tree-v1":
            inner = tabicl_subgroup_tree_from_dict(values["inner"], limits=options.limits)
        elif version == "tabicl-causal-mlp-v1":
            inner = tabicl_causal_mlp_from_dict(values["inner"], limits=options.limits)
        elif version == "tabicl-converted-mlp-v1":
            inner = tabicl_converted_mlp_from_dict(values["inner"], limits=options.limits)
        else:
            raise ValueError("unknown addressed source inner version")
        return TabICLAddressedSource(
            request,
            values["task_id"],
            values["episode_seed"],
            shape,
            classes,
            inner,
            values["version"],
        )
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed addressed source archive") from error


def generate_source_inner(
    inner: SourceInner, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if isinstance(inner, TabICLSubgroupTree):
        return generate_tabicl_subgroup_tree(inner, seed=seed, task_id=task_id, device=device)
    if isinstance(inner, TabICLCausalMLP):
        return generate_tabicl_causal_mlp(inner, seed=seed, task_id=task_id, device=device)
    return generate_tabicl_converted_mlp(inner, seed=seed, task_id=task_id, device=device)


def generate_tabicl_addressed_source(
    recipe: TabICLAddressedSource, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if (
        type(seed) is not int
        or type(task_id) is not int
        or (seed, task_id) != (recipe.episode_seed, recipe.task_id)
    ):
        raise ValueError("addressed source requires retained global identity")
    recipe.validate_custody()
    task = generate_source_inner(recipe.inner, seed=seed, task_id=task_id, device=device)
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    card = {
        "version": recipe.version,
        "family": "tabicl_addressed_source",
        "mechanism": recipe.mechanism,
        "logical_coordinates": recipe.address.coordinates,
        "group_id": recipe.address.group_id,
        "shape": {
            "rows": recipe.shape.rows,
            "context_rows": recipe.shape.context_rows,
            "features": recipe.shape.features,
            "max_features": recipe.shape.max_features,
        },
        "qualification": (
            "Pinned shape/group/subgroup laws with independently addressed r0 streams; "
            "r0 split-row identity; unsupported shapes reject without clipping; "
            "no source split repair or dataset retries"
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
