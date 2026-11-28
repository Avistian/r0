"""Bounded reconstruction of standalone request and frozen batch-task records."""

from typing import Any, cast

from r0.modules.priors.lib.batch_quantile_buckets import batch_quantile_buckets_from_dict
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_realization
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.tabforest_realization import RealizedTabForestRecipe
from r0.modules.priors.lib.tabforest_recipe import TabForestRecipe, TabForestShape


def tabforest_from_dict(
    data: Any, *, limits: CausalLimits
) -> TabForestRecipe | RealizedTabForestRecipe:
    if type(data) is not dict:
        raise ValueError("TabForest recipe must be an object")
    data = cast(dict[str, Any], data)
    if data.get("version") == "tabforest-batch-request-r0-v1":
        raw = fitted_object(data, TabForestRecipe)
        raw["limits"] = CausalLimits(**fitted_object(raw.get("limits", {}), CausalLimits))
        request = TabForestRecipe(**raw)
        request.admit(limits)
        return request
    raw = fitted_object(data, RealizedTabForestRecipe)
    request_data = raw.get("request")
    if (
        type(request_data) is not dict
        or cast(dict[str, Any], request_data).get("version") != "tabforest-batch-request-r0-v1"
    ):
        raise ValueError("realized TabForest requires a request")
    request = tabforest_from_dict(request_data, limits=limits)
    if type(request) is not TabForestRecipe:
        raise ValueError("realized TabForest requires a request")
    raw["request"] = request
    shape = fitted_object(raw.get("shape"), TabForestShape)
    shape["cardinalities"] = fitted_array(shape.get("cardinalities"), 256)
    raw["shape"] = TabForestShape(**shape)
    raw["fit"] = decode_fitted_realization(raw.get("fit"))
    raw["columns"] = fitted_array(raw.get("columns"), 256)
    raw["feature_maps"] = tuple(
        batch_quantile_buckets_from_dict(v) for v in fitted_array(raw.get("feature_maps"), 256)
    )
    raw["target_map"] = batch_quantile_buckets_from_dict(raw.get("target_map"))
    return RealizedTabForestRecipe(**raw)
