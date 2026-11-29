"""Strict archive replay and identity-bound converted subgroup-tree emission."""

import json
from dataclasses import asdict, replace
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.source_root_batch import source_root_batch_reference_from_dict
from r0.modules.priors.lib.source_root_profile_decoding import sampled_source_root_profile_from_dict
from r0.modules.priors.lib.tabicl_conversion_decoding import tabicl_conversion_from_dict
from r0.modules.priors.lib.tabicl_group_decoding import tabicl_subgroup_from_dict
from r0.modules.priors.lib.tabicl_population_network import population_context
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.xgboost_parameter_decoding import sampled_xgboost_plan_from_dict
from r0.modules.priors.lib.xgboost_population_decoding import population_xgboost_fit_from_dict

_DEFAULT = CausalLimits()


def tabicl_subgroup_tree_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLSubgroupTree:
    """Decode and replay without importing XGBoost or fitting models."""
    admit_function_metadata(data, limits)
    try:
        fields = gp_fields(data, TabICLSubgroupTree)
        fields["subgroup"] = tabicl_subgroup_from_dict(fields["subgroup"], limits=limits)
        base = functional_recipe_from_dict(fields["base"], limits=limits)
        fields["base"] = base
        fields["roots"] = sampled_source_root_profile_from_dict(fields["roots"], limits=limits)
        fields["values"] = tuple(
            fitted_array(row, base.task.features)
            for row in fitted_array(fields["values"], base.task.rows)
        )
        fields["batch"] = source_root_batch_reference_from_dict(fields["batch"])
        fields["root_raw"] = tuple(
            decode_fitted_raw_draw(r) for r in fitted_array(fields["root_raw"], base.task.features)
        )
        fields["parameters"] = tuple(
            sampled_xgboost_plan_from_dict(r, limits=limits)
            for r in fitted_array(fields["parameters"], 3)
        )
        fits = tuple(
            population_xgboost_fit_from_dict(r, limits=limits)
            for r in fitted_array(fields["fits"], 3)
        )
        fields["fits"] = fits
        if len(fits) != len(base.nodes) - 1:
            raise ValueError("tree sequential fit count differs")
        for key in ("initial", "final"):
            fields[key] = tuple(
                GeneratorSnapshot(**gp_fields(r, GeneratorSnapshot))
                for r in fitted_array(fields[key], 8)
            )
        runtime = replace(
            base,
            nodes=(base.nodes[0],)
            + tuple(
                replace(node, function=fit.function)
                for node, fit in zip(base.nodes[1:], fits, strict=True)
            ),
        )
        original = generate_functional_causal(
            runtime,
            seed=fields["seed"],
            task_id=fields["task_id"],
            root_populations=population_context(
                fields["values"], fields["seed"], fields["task_id"]
            ),
        )
        fields["conversion"] = tabicl_conversion_from_dict(
            fields["conversion"], original.inputs.numpy(), original.scores.numpy(), limits=limits
        )
        result = TabICLSubgroupTree(**fields)
        if not construction_matches(result, data):
            raise ValueError("tree archive differs from exact reconstruction")
        return result
    except (
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        IndexError,
    ) as error:
        raise ValueError("malformed subgroup tree archive") from error


def generate_tabicl_subgroup_tree(
    recipe: TabICLSubgroupTree, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if any(type(v) is not int for v in (seed, task_id)) or (seed, task_id) != (
        recipe.seed,
        recipe.task_id,
    ):
        raise ValueError("subgroup tree requires its retained table identity")
    recipe.validate_custody()
    original = generate_functional_causal(
        recipe.runtime, seed=seed, task_id=task_id, device=device, root_populations=recipe.context()
    )
    config = asdict(recipe)
    record = json.loads(original.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    k = recipe.conversion.options.classes
    card = {
        "version": recipe.version,
        "family": "tabicl_subgroup_tree",
        "group_id": recipe.subgroup.group.group_id,
        "subgroup_id": recipe.subgroup.subgroup_id,
        "population_id": recipe.context().population_id,
        "root_normalization": asdict(recipe.batch),
        "requested_classes": k,
        "occupied_classes": sorted(set(recipe.conversion.targets)) if k else [],
        "qualification": (
            "TabICL 9530bd6 per-table tree geometry and shared controls; "
            "actual normalized table roots; NumPy draws and r0 CPU XGBoost "
            "3.4.1 settings; no split repair or retries"
        ),
        "runtime": json.loads(original.mechanism_json),
    }
    source = record_fingerprint((config, seed, task_id))
    return replace(
        original,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.split, recipe.task.context_rows)),
        task_type=recipe.task.task_type,
        classes=tuple(str(i) for i in range(k)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
        inputs=torch.tensor(recipe.conversion.features, dtype=torch.float64, device=device),
        targets=torch.tensor(
            recipe.conversion.targets, dtype=torch.int64 if k else torch.float64, device=device
        ),
        probabilities=None,
        feature_schema=(TrainingFeature(),) * recipe.task.features,
        target_origin="native-variable-v1",
    )
