"""Append a contextual causal policy inside the existing guarded generation worker."""

import json
from dataclasses import asdict
from typing import Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.typed_policy_construction import typed_policy_inputs
from r0.modules.priors.lib.intervention_chain_records import ORIGIN_TYPES
from r0.modules.priors.lib.intervention_chain_runtime import chain_runtime


def construct_chain(
    fields: dict[str, Any], *, limits: p.CausalLimits
) -> p.InterventionChain | p.PopulationXGBoostInterventionChain:
    if set(fields) != {"parent_record", "policy_json", "basis"}:
        raise ValueError("chain construction requires its retained parent, policy and basis")
    record = json.loads(json.dumps(fields["parent_record"], allow_nan=False))
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("Nested policies cannot discard observation or other source receipts.")
    parent = p.recipe_from_dict(record["recipe"], limits=limits)
    if isinstance(parent, (p.XGBoostPopulationGraph, p.PopulationXGBoostInterventionChain)):
        from r0.modules.generation.lib.population_xgboost_chain_construction import (
            construct_population_xgboost_chain,
        )

        return construct_population_xgboost_chain(
            record, parent, fields["policy_json"], fields["basis"], limits=limits
        )
    if not isinstance(parent, (*ORIGIN_TYPES, p.InterventionChain)):
        raise ValueError(
            "nested policies require an ordinary causal source; source wrappers remain unsupported"
        )
    basis = fields["basis"]
    if basis not in ("origin", "current"):
        raise ValueError("chain basis must be origin or current")
    selected = parent
    if isinstance(parent, p.InterventionChain):
        selected = parent.origin if basis == "origin" else chain_runtime(parent)[0]
    draft = json.loads(fields["policy_json"])
    if (
        type(draft) is not dict
        or cast(dict[str, Any], draft).get("profile") != "explicit-typed-policy-r0-v1"
    ):
        raise ValueError("chain policies require the explicit typed r0 profile")
    request, seeds = typed_policy_inputs(
        {**record, "recipe": asdict(selected)}, cast(dict[str, Any], draft), limits=limits
    )
    streams = [np.random.default_rng(seed) for seed in seeds]
    result = p.sample_intervention_chain(
        parent,
        request,
        basis=basis,
        selection_rng=streams[0],
        value_rng=streams[1],
        calibration_rng=streams[2],
    )
    p.recipe_from_dict(asdict(result), limits=limits)
    return result
