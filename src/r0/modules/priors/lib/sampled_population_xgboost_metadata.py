"""Check sampled population plan bindings and aggregate cost before RNG restore."""

from dataclasses import asdict, fields, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.gp_column_decoding import gp_payload_equal
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.recursive_population_ancestors import PopulationAncestors
from r0.modules.priors.lib.sampled_population_xgboost import admit_sampled_population_xgboost
from r0.modules.priors.lib.xgboost_parameter_decoding import xgboost_parameter_prior_from_dict
from r0.modules.priors.lib.xgboost_parameter_sampling import (
    SampledXGBoostPlan,
    XGBoostParameterPrior,
)
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan


def preflight_population_parameters(
    raw: dict[str, Any],
    base: PopulationAncestors,
    plans: tuple[tuple[int, PopulationXGBoostPlan], ...],
    limits: CausalLimits,
    budget: RawDrawLimits,
) -> tuple[int, int]:
    pairs = raw["parameter_samples"]
    if type(pairs) not in (list, tuple) or len(pairs) != len(plans):
        raise ValueError("sampled population XGBoost parameter/fit binding count differs")
    priors: list[tuple[int, XGBoostParameterPrior]] = []
    previous: dict[str, Any] | None = None
    for pair, (node, plan) in zip(pairs, plans, strict=True):
        if (
            type(pair) not in (list, tuple)
            or len(pair) != 2
            or type(pair[0]) is not int
            or pair[0] != node
        ):
            raise ValueError("sampled population XGBoost parameter node binding differs")
        sample = fitted_object(pair[1], SampledXGBoostPlan)
        if set(sample) != {f.name for f in fields(SampledXGBoostPlan)}:
            raise ValueError("sampled population XGBoost requires complete parameter fields")
        if sample["version"] != "sampled-population-xgboost-plan-v1" or not gp_payload_equal(
            sample["plan"], asdict(plan)
        ):
            raise ValueError("sampled population XGBoost plan binding differs")
        prior = xgboost_parameter_prior_from_dict(sample["prior"], limits=limits)
        if type(prior.base) is not PopulationXGBoostPlan:
            raise ValueError("sampled population XGBoost requires population priors")
        if (
            replace(prior.base, depth=plan.depth, estimators=plan.estimators) != plan
            or not 2 <= plan.depth <= prior.depth_cap
            or not 1 <= plan.estimators <= prior.count_cap
        ):
            raise ValueError("sampled population XGBoost prior/plan binding differs")
        if previous is not None and not gp_payload_equal(
            previous["final_rng"], sample["initial_rng"]
        ):
            raise ValueError("sampled population XGBoost parameter stream chain differs")
        priors.append((node, prior))
        previous = sample
    reserve_numbers, reserve_bytes = admit_sampled_population_xgboost(
        base,
        tuple(priors),
        raw["population"],
        raw["fit_seed"],
        raw["fit_task_id"],
        limits,
        budget,
    )
    numbers, storage = observation_metadata_cost(pairs, limits)
    if numbers > reserve_numbers or 4 * storage > reserve_bytes:
        raise ValueError("sampled population XGBoost parameter metadata exceeds reservation")

    return reserve_numbers, reserve_bytes
