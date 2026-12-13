"""Bounded request and realized task decoding for Mitra populations."""

from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_population_decoding import mixed_population_from_dict
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.mitra_compact import COMPACT_REQUEST, compact_from_dict
from r0.modules.priors.lib.mitra_population import mitra_population_from_dict
from r0.modules.priors.lib.mitra_recipe import MitraRecipe, RealizedMitraRecipe
from r0.modules.priors.lib.population_forest_sampling import population_plan_from_dict


def mitra_from_dict(data: Any, *, limits: CausalLimits) -> MitraRecipe | RealizedMitraRecipe:
    admit_function_metadata(data, limits)
    if type(data) is not dict:
        raise ValueError("Mitra recipe must be an object")
    data = cast(dict[str, Any], data)
    if data.get("version") in ("mitra-task-request-r0-v1", COMPACT_REQUEST):
        raw = fitted_object(data, MitraRecipe)
        raw["plan"] = population_plan_from_dict(raw.get("plan", {}))
        raw["mixed"] = mixed_population_from_dict(raw.get("mixed", {}))
        raw["limits"] = CausalLimits(**fitted_object(raw.get("limits", {}), CausalLimits))
        request = MitraRecipe(**raw)
        request.admit(limits)
        return request
    raw = fitted_object(data, RealizedMitraRecipe)
    request_data = raw.get("request")
    if type(request_data) is not dict or cast(dict[str, Any], request_data).get("version") not in (
        "mitra-task-request-r0-v1",
        COMPACT_REQUEST,
    ):
        raise ValueError("realized Mitra requires its request")
    request = mitra_from_dict(request_data, limits=limits)
    if type(request) is not MitraRecipe:
        raise ValueError("realized Mitra requires its request")
    raw["request"] = request
    raw["population"] = (
        compact_from_dict(raw.get("population"), limits)
        if request.version == COMPACT_REQUEST
        else mitra_population_from_dict(raw.get("population"), limits=limits)
    )
    return RealizedMitraRecipe(**raw)
