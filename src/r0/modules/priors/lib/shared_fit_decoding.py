"""Bounded shared-population reconstruction; replay never imports a fit backend."""

from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_population_decoding import mixed_population_from_dict
from r0.modules.priors.lib.fitted_tree_decoding import (
    decode_fitted_tree,
    fitted_array,
    fitted_object,
)
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.population_forest_sampling import population_plan_from_dict
from r0.modules.priors.lib.shared_fit_backend import SharedFitPlan, admit_shared_backend
from r0.modules.priors.lib.shared_fit_graph import SharedPopulationGraph, SharedPopulationNodeFit
from r0.modules.priors.lib.shared_fit_population import SharedFitPopulation
from r0.modules.priors.lib.shared_fit_resampling import (
    SharedFitResampling,
    SharedFitResamplingPrior,
)
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan
from r0.modules.priors.lib.xgboost_vector_graph import decode_xgboost_vector

_DEFAULT_LIMITS = CausalLimits()


def shared_fit_plan_from_dict(data: Any) -> SharedFitPlan:
    if (
        isinstance(data, dict)
        and cast(dict[str, Any], data).get("version") == "population-xgboost-hist-fit-plan-v1"
    ):
        return PopulationXGBoostPlan(**fitted_object(data, PopulationXGBoostPlan))
    return population_plan_from_dict(data)


def shared_fit_population_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT_LIMITS
) -> SharedFitPopulation:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, SharedFitPopulation)
    fields["plan"] = population_plan_from_dict(fields.get("plan"))
    fields["plan"].admit(limits)
    for key in ("inputs", "targets"):
        fields[key] = tuple(fitted_array(row, 256) for row in fitted_array(fields.get(key), 1024))
    fields["cardinalities"] = fitted_array(fields.get("cardinalities"), 256)
    fields["raw_draws"] = tuple(
        decode_fitted_raw_draw(v) for v in fitted_array(fields.get("raw_draws"), 2048)
    )
    if fields.get("mixed") is not None:
        fields["mixed"] = mixed_population_from_dict(fields["mixed"])
    return SharedFitPopulation(**fields)


def shared_population_graph_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT_LIMITS
) -> SharedPopulationGraph:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, SharedPopulationGraph)
    fields["source"] = functional_recipe_from_dict(fields["source"], limits=limits)
    fields["population"] = shared_fit_population_from_dict(fields.get("population"), limits=limits)
    fields["resampling"] = SharedFitResampling(
        **fitted_object(fields.get("resampling"), SharedFitResampling)
    )
    if fields.get("resampling_prior") is not None:
        prior = fitted_object(fields["resampling_prior"], SharedFitResamplingPrior)
        prior["choices"] = tuple(
            fitted_array(c, 2) for c in fitted_array(prior.get("choices"), 128)
        )
        prior["probabilities"] = fitted_array(prior.get("probabilities"), 128)
        fields["resampling_prior"] = SharedFitResamplingPrior(**prior)
    fits: list[SharedPopulationNodeFit] = []
    for item in fitted_array(fields.get("fits"), 128):
        fit = fitted_object(item, SharedPopulationNodeFit)
        fit["plan"] = shared_fit_plan_from_dict(fit.get("plan"))
        admit_shared_backend(fit["plan"], limits)
        fit["function"] = (
            decode_xgboost_vector(fit["function"])
            if isinstance(fit["plan"], PopulationXGBoostPlan)
            else decode_fitted_tree(fit["function"])
        )
        for key in ("inputs", "targets"):
            fit[key] = tuple(fitted_array(row, 256) for row in fitted_array(fit.get(key), 1024))
        for key in ("indices", "backend_seeds", "backend_parameters"):
            fit[key] = fitted_array(fit.get(key), 1024)
        fits.append(SharedPopulationNodeFit(**fit))
    fields["fits"] = tuple(fits)
    return SharedPopulationGraph(**fields)
