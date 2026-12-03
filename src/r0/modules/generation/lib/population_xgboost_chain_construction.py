"""Append against actual fitted XGBoost equations while keeping the whole source."""

import json
from dataclasses import asdict
from typing import Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.typed_policy_construction import typed_policy_inputs
from r0.modules.priors.lib.intervention_chain_runtime import chain_runtime
from r0.modules.priors.lib.population_xgboost_chain_records import ordinary_chain


def construct_population_xgboost_chain(
    record: dict[str, Any],
    parent: p.XGBoostPopulationGraph | p.PopulationXGBoostInterventionChain,
    policy_json: str,
    basis: str,
    *,
    limits: p.CausalLimits,
) -> p.PopulationXGBoostInterventionChain:
    if basis not in ("origin", "current"):
        raise ValueError("population XGBoost chain basis must be origin or current")
    source = parent.source if isinstance(parent, p.PopulationXGBoostInterventionChain) else parent
    selected = source.runtime
    if isinstance(parent, p.PopulationXGBoostInterventionChain) and basis == "current":
        selected = chain_runtime(ordinary_chain(parent))[0]
    draft = json.loads(policy_json)
    if (
        type(draft) is not dict
        or cast(dict[str, Any], draft).get("profile") != "explicit-typed-policy-r0-v1"
    ):
        raise ValueError("population XGBoost chains require the explicit typed r0 profile")
    request, seeds = typed_policy_inputs(
        {**record, "recipe": asdict(selected)}, cast(dict[str, Any], draft), limits=limits
    )
    result = p.sample_population_xgboost_policy(
        parent,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(seeds[0]),
        value_rng=np.random.default_rng(seeds[1]),
        calibration_rng=np.random.default_rng(seeds[2]),
    )
    p.recipe_from_dict(asdict(result), limits=limits)
    return result
