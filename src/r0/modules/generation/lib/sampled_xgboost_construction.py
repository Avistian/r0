"""Guarded independent XGBoost fits with retained parameter-prior draws."""

from typing import Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.priors.lib.xgboost_parameter_decoding import xgboost_parameter_prior_from_dict


def construct_sampled_xgboost(
    fields: dict[str, Any], *, seed: int, limits: p.CausalLimits
) -> p.SampledXGBoostGraph:
    if set(fields) != {"skeleton", "priors"}:
        raise ValueError("sampled XGBoost construction requires skeleton and priors")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("construction seed must be an integer in [0, 2**63)")
    skeleton = p.recipe_from_dict(fields["skeleton"], limits=limits)
    if type(skeleton) is not p.FunctionalCausalRecipe:
        raise ValueError("sampled XGBoost requires an authored functional graph")
    entries = fields["priors"]
    if type(entries) not in (tuple, list) or not 1 <= len(entries) <= limits.nodes:
        raise ValueError("sampled XGBoost requires bounded node/prior selections")
    priors: list[tuple[int, p.XGBoostParameterPrior]] = []
    for raw in cast(list[Any], entries):
        if type(raw) is not dict or set(cast(dict[str, Any], raw)) != {"node", "prior"}:
            raise ValueError("each sampled XGBoost selection requires node and prior")
        entry = cast(dict[str, Any], raw)
        index = entry["node"]
        if type(index) is not int or not 0 <= index < len(skeleton.nodes):
            raise ValueError("sampled XGBoost requires existing integer nodes")
        if priors and index <= priors[-1][0]:
            raise ValueError("sampled XGBoost nodes must be ordered and unique")
        prior = xgboost_parameter_prior_from_dict(entry["prior"], limits=skeleton.limits)
        if type(prior.base) is not p.XGBoostFitPlan:
            raise ValueError("independent graph fitting does not support population-fit priors")
        priors.append((index, prior))
    # The public sampler admits all geometry and aggregate fit workspace before
    # consuming any stream or calling the backend. Its transaction preserves all
    # four streams on failure and its result retains each fit and parameter draw.
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    return p.sample_parameterized_xgboost_graph(
        skeleton,
        tuple(priors),
        parameter_rng=streams[0],
        input_rng=streams[1],
        target_rng=streams[2],
        backend_rng=streams[3],
    )
