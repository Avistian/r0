"""Strict saved diversity selections, preserving source and calibration custody."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.diverse_observation import DiverseObservationRecipe
from r0.modules.priors.lib.diversity_selector import DiversitySelection, DiversitySelectionPlan
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.network_observation_decoding import network_observation_request_from_dict

_DEFAULT = CausalLimits()


def diverse_observation_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT
) -> DiverseObservationRecipe:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, DiverseObservationRecipe)
    fields["source"] = functional_recipe_from_dict(fields["source"], limits=limits)
    fields["plan"] = DiversitySelectionPlan(**fitted_object(fields["plan"], DiversitySelectionPlan))
    fields["candidates"] = tuple(
        fitted_array(r, 2) for r in fitted_array(fields["candidates"], 1024)
    )
    fields["calibration"] = tuple(
        fitted_array(r, 1024) for r in fitted_array(fields["calibration"], 1024)
    )
    selected = fitted_object(fields["selection"], DiversitySelection)
    for key in ("indices", "initial_indices", "means", "scales"):
        selected[key] = fitted_array(selected[key], 1024)
    selected["centers"] = tuple(
        fitted_array(r, 1024) for r in fitted_array(selected["centers"], 1024)
    )
    fields["selection"] = DiversitySelection(**selected)
    if fields.get("network_request") is not None:
        fields["network_request"] = network_observation_request_from_dict(
            fields["network_request"], limits=limits
        )
    return DiverseObservationRecipe(**fields)
