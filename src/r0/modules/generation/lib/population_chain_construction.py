"""Build a Row-bound policy prefix from its exact retained parent inside the worker."""

import json
from dataclasses import asdict
from typing import Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.typed_policy_construction import typed_policy_inputs
from r0.modules.priors.lib.intervention_chain_runtime import fold_chain_runtime
from r0.modules.priors.lib.population_policy_records import SOURCE_TYPES


def construct_population_chain(
    fields: dict[str, Any], *, limits: p.CausalLimits
) -> p.PopulationInterventionChain:
    if set(fields) != {"parent_record", "policy_json", "basis"}:
        raise ValueError("Row chain construction requires retained parent, policy and basis")
    record = json.loads(json.dumps(fields["parent_record"], allow_nan=False))
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("Nested policies do not support observed or wrapped parent records")
    parent = p.recipe_from_dict(record["recipe"], limits=limits)
    if not isinstance(parent, (*SOURCE_TYPES, p.PopulationInterventionChain)):
        raise ValueError("Row chains require a complete row-owned source or retained Row chain")
    original = parent if isinstance(parent, p.RecursivePopulationGraph) else parent.original
    if (record["seed"], record["task_id"]) != (original.seed, original.task_id):
        raise ValueError("Row chain parent record identity differs from retained source")
    basis = fields["basis"]
    if basis not in ("origin", "current"):
        raise ValueError("Row chain basis must be origin or current")
    selected = original.request.base
    if isinstance(parent, p.PopulationInterventionChain) and basis == "current":
        selected = fold_chain_runtime(original.request.base, tuple(s.policy for s in parent.steps))[
            0
        ]
    draft = json.loads(fields["policy_json"])
    if (
        type(draft) is not dict
        or cast(dict[str, Any], draft).get("profile") != "explicit-typed-policy-r0-v1"
    ):
        raise ValueError("Row chains require the explicit typed r0 profile")
    request, seeds = typed_policy_inputs(
        {**record, "recipe": asdict(selected)}, cast(dict[str, Any], draft), limits=limits
    )
    result = p.sample_population_intervention_chain(
        parent,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(seeds[0]),
        value_rng=np.random.default_rng(seeds[1]),
        calibration_rng=np.random.default_rng(seeds[2]),
    )
    p.recipe_from_dict(asdict(result), limits=limits)
    return result
