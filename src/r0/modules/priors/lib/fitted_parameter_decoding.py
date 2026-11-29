"""Strict bounded reconstruction of sampled fit laws and replay-bound plans."""

from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.fitted_parameter_laws import FittedParameterLaw
from r0.modules.priors.lib.fitted_parameter_prior import FittedTreeParameterPrior
from r0.modules.priors.lib.fitted_parameter_sampling import SampledFittedTreePlan
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.forest_sampling_plan import fitted_plan_from_dict
from r0.modules.priors.lib.forest_sampling_prior import ForestSamplingParameterPrior
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord

_DEFAULT_LIMITS = CausalLimits()


def fitted_parameter_prior_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT_LIMITS
) -> FittedTreeParameterPrior:
    admit_function_metadata(data, limits)
    cls = (
        ForestSamplingParameterPrior
        if isinstance(data, dict)
        and cast(dict[str, Any], data).get("version") == "forest-sampling-parameter-prior-r0-v1"
        else FittedTreeParameterPrior
    )
    values = fitted_object(data, cls)
    values["base"] = fitted_plan_from_dict(values.get("base"))
    values["laws"] = decode_fitted_parameter_laws(
        values.get("laws", ()), maximum=11 if cls is ForestSamplingParameterPrior else 8
    )
    if "raw_limits" in values:
        values["raw_limits"] = RawDrawLimits(**fitted_object(values["raw_limits"], RawDrawLimits))
    prior = cls(**values)
    prior.admit(limits)
    return prior


def sampled_fitted_plan_from_dict(
    data: Any, *, limits: CausalLimits = _DEFAULT_LIMITS
) -> SampledFittedTreePlan:
    admit_function_metadata(data, limits)
    values = fitted_object(data, SampledFittedTreePlan)
    values["prior"] = fitted_parameter_prior_from_dict(values["prior"], limits=limits)
    values["plan"] = fitted_plan_from_dict(values["plan"])
    for key in ("initial_rng", "final_rng"):
        values[key] = GeneratorSnapshot(**fitted_object(values[key], GeneratorSnapshot))
    values["raw"] = tuple(
        decode_scalar_parameter_draw(v)
        for v in fitted_array(
            values["raw"], 11 if isinstance(values["prior"], ForestSamplingParameterPrior) else 8
        )
    )
    values["unused_parameters"] = fitted_array(values.get("unused_parameters", ()), 1)
    return SampledFittedTreePlan(**values)


def decode_scalar_parameter_draw(data: Any) -> RawDrawRecord:
    fields = fitted_object(data, RawDrawRecord)
    fitted_array(fields.get("values"), 1)
    fitted_array(fields.get("shape"), 0)
    return decode_fitted_raw_draw(fields)


def decode_fitted_parameter_laws(
    data: Any, *, maximum: int = 8
) -> tuple[tuple[str, FittedParameterLaw], ...]:
    laws: list[tuple[str, FittedParameterLaw]] = []
    for pair in fitted_array(data, maximum):
        entry = fitted_array(pair, 2)
        if len(entry) != 2:
            raise ValueError("parameter laws require name/law pairs")
        law = fitted_object(entry[1], FittedParameterLaw)
        for key in ("values", "probabilities"):
            if key in law:
                law[key] = fitted_array(law[key], 128)
        laws.append((entry[0], FittedParameterLaw(**law)))
    return tuple(laws)
