"""Whole-source typed composition; exported parameter edits never refit XGBoost."""

from dataclasses import asdict
from typing import Any, cast, overload

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.population_xgboost_chain_records import (
    PopulationXGBoostInterventionChain,
)
from r0.modules.priors.lib.population_xgboost_policy_admission import (
    admit_population_xgboost_policy,
)
from r0.modules.priors.lib.population_xgboost_policy_records import SampledPopulationXGBoostPolicy
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.typed_policy_decoding import typed_policy_from_dict
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.typed_policy_sampling import sample_typed_intervention_policy
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph
from r0.modules.priors.lib.xgboost_population_graph_decoding import (
    xgboost_population_graph_from_dict,
)


@overload
def sample_population_xgboost_policy(
    source: XGBoostPopulationGraph,
    request: TypedInterventionPolicyRequest,
    *,
    basis: None = None,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> SampledPopulationXGBoostPolicy: ...


@overload
def sample_population_xgboost_policy(
    source: XGBoostPopulationGraph | PopulationXGBoostInterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: str,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> PopulationXGBoostInterventionChain: ...


@overload
def sample_population_xgboost_policy(
    source: PopulationXGBoostInterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: None = None,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> PopulationXGBoostInterventionChain: ...


def sample_population_xgboost_policy(
    source: XGBoostPopulationGraph | PopulationXGBoostInterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: str | None = None,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> SampledPopulationXGBoostPolicy | PopulationXGBoostInterventionChain:
    if basis is not None or isinstance(source, PopulationXGBoostInterventionChain):
        from r0.modules.priors.lib.population_xgboost_chain_sampling import (
            sample_population_xgboost_chain,
        )

        return sample_population_xgboost_chain(
            source,
            request,
            basis="current" if basis is None else basis,
            selection_rng=selection_rng,
            value_rng=value_rng,
            calibration_rng=calibration_rng,
        )
    if (
        not isinstance(cast(object, source), XGBoostPopulationGraph)
        or type(request) is not TypedInterventionPolicyRequest
    ):
        raise ValueError("population XGBoost policy needs its whole source and typed request")
    admit_population_xgboost_policy(asdict(source), asdict(request), limits=request.limits)
    xgboost_population_graph_from_dict(asdict(source), limits=request.limits)
    with raw_transactions(
        {"selection": selection_rng, "values": value_rng, "calibration": calibration_rng}, None
    ) as (streams, _):
        policy = sample_typed_intervention_policy(
            request,
            selection_rng=streams["selection"],
            value_rng=streams["values"],
            calibration_rng=streams["calibration"],
        )
        result = SampledPopulationXGBoostPolicy(source, policy)
        observation_metadata_cost(asdict(result), request.limits)
        return result


def population_xgboost_policy_from_dict(data: Any, *, limits: CausalLimits):
    observation_metadata_cost(data, limits)
    raw = gp_fields(data, SampledPopulationXGBoostPolicy)
    if raw["version"] != "sampled-population-xgboost-policy-r0-v1":
        raise ValueError("invalid population XGBoost policy version")
    if type(raw["policy"]) is not dict or "request" not in raw["policy"]:
        raise ValueError("population XGBoost policy needs a complete typed policy record")
    admit_population_xgboost_policy(raw["source"], raw["policy"]["request"], limits=limits)
    # The existing typed decoder admits all retained raw/snapshot costs before
    # any RNG restore. Decode it before replaying the separately retained fit.
    policy = typed_policy_from_dict(raw["policy"], limits=limits)
    source = xgboost_population_graph_from_dict(raw["source"], limits=limits)
    return SampledPopulationXGBoostPolicy(source, policy)
