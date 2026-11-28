"""Bounded reconstruction of source-bound standalone direct forest tasks."""

from dataclasses import asdict
from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.direct_forest_recipe import (
    DirectForestRecipe,
    RealizedDirectForestRecipe,
)
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.mixed_feature_population import (
    MixedFeaturePlan,
    mixed_feature_population_from_dict,
)
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.recursive_forest_decoding import (
    recursive_forest_plan_from_dict,
    sampled_recursive_forest_from_dict,
)
from r0.modules.priors.lib.recursive_forest_plan import RecursiveForestPlan


def direct_forest_from_dict(
    data: Any, *, limits: CausalLimits
) -> DirectForestRecipe | RealizedDirectForestRecipe:
    admit_function_metadata(data, limits)
    if type(data) is not dict:
        raise ValueError("direct forest recipe must be an object")
    data = cast(dict[str, Any], data)
    if data.get("version") == "direct-forest-task-request-r0-v1":
        raw = fitted_object(data, DirectForestRecipe)
        plan = {
            **asdict(RecursiveForestPlan()),
            **fitted_object(raw.get("plan", {}), RecursiveForestPlan),
        }
        raw["plan"] = recursive_forest_plan_from_dict(plan)
        features = fitted_object(raw.get("features", {}), MixedFeaturePlan)
        if "categorical_fraction" in features:
            features["categorical_fraction"] = fitted_array(features["categorical_fraction"], 2)
        raw["features"] = MixedFeaturePlan(**features)
        raw["limits"] = CausalLimits(**fitted_object(raw.get("limits", {}), CausalLimits))
        raw["raw_limits"] = RawDrawLimits(**fitted_object(raw.get("raw_limits", {}), RawDrawLimits))
        request = DirectForestRecipe(**raw)
        request.admit(limits)
        return request
    raw = fitted_object(data, RealizedDirectForestRecipe)
    request_data = raw.get("request")
    if (
        type(request_data) is not dict
        or cast(dict[str, Any], request_data).get("version") != "direct-forest-task-request-r0-v1"
    ):
        raise ValueError("realized direct forest requires its request")
    request = direct_forest_from_dict(request_data, limits=limits)
    if type(request) is not DirectForestRecipe:
        raise ValueError("realized direct forest requires its request")
    raw["request"] = request
    raw["population"] = mixed_feature_population_from_dict(raw.get("population"), limits=limits)
    raw["forest"] = sampled_recursive_forest_from_dict(raw.get("forest"), limits=limits)
    return RealizedDirectForestRecipe(**raw)
