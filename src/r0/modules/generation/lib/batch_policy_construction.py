"""Guarded Explorer drafts retain the complete original batch and fitting custody."""

from dataclasses import asdict
from typing import Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.priors.lib.batch_policy_admission import admit_batch_policy_request

BATCH_SOURCES = ("actual-batch-graph-recipe-v1", "actual-typed-batch-graph-recipe-v1")


def _plain_record(record: dict[str, Any]) -> None:
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("observed or wrapped batch archives require their complete outer workflow")


def construct_batch_change(
    record: dict[str, Any], changes: Any, *, mode: Any, population: Any, limits: p.CausalLimits
):
    _plain_record(record)
    if mode != "matched" or type(population) is not int or population != 1:
        raise ValueError("retained batch changes support matched original rows only")
    return p.recipe_from_dict(
        {
            "version": "matched-batch-graph-intervention-v1",
            "source": record["recipe"],
            "interventions": changes,
            "mode": mode,
        },
        limits=limits,
    )


def _seed(value: Any) -> int:
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("batch policy streams require exact nonnegative integer seeds")
    return value


def construct_batch_policy(
    record: dict[str, Any], fields: dict[str, Any], *, limits: p.CausalLimits
):
    _plain_record(record)
    allowed = {"streams", "locations", "eligibility", "count", "fraction", "raw_limits"}
    if set(fields) - allowed:
        raise ValueError("batch policy draft cannot replace its source or unsupported lifecycle")
    seeds = fields.get("streams")
    if type(seeds) is not list or len(cast(list[Any], seeds)) != 2:
        raise ValueError("batch policy requires selection and value stream seeds")
    selection, values = (_seed(value) for value in cast(list[Any], seeds))
    locations = fields.get("locations")
    if type(locations) is not list or any(type(a) is not dict for a in cast(list[Any], locations)):
        raise ValueError("batch policy requires an explicit location array")
    normalized: list[dict[str, Any]] = []
    for item in cast(list[dict[str, Any]], locations):
        address = dict(item)
        for key in ("channels", "probabilities"):
            if key in address:
                if type(address[key]) is not list:
                    raise ValueError("batch policy channels and probabilities require arrays")
                address[key] = tuple(address[key])
        normalized.append(asdict(p.InterventionPolicyLocation(**address)))
    raw: dict[str, Any] = {
        "source": record["recipe"],
        "locations": normalized,
        "eligibility": fields.get("eligibility", []),
        "count": fields.get("count"),
        "fraction": fields.get("fraction", 0.05),
        "limits": asdict(limits),
        "raw_limits": fields.get("raw_limits", asdict(p.RawDrawLimits())),
        "version": "batch-intervention-policy-request-v1",
    }
    # Reject metadata before any original source snapshot is restored.
    _, addresses, eligible, _, cap, budget = admit_batch_policy_request(raw, limits=limits)
    source = p.recipe_from_dict(record["recipe"], limits=cap)
    if not isinstance(source, (p.BatchGraphRecipe, p.TypedBatchGraphRecipe)):
        raise ValueError("batch policy requires an original fitted batch")
    request = p.BatchInterventionPolicyRequest(
        source,
        addresses,
        eligible,
        raw["count"],
        raw["fraction"],
        cap,
        budget,
    )
    result = p.sample_batch_intervention_policy(
        request,
        selection_rng=np.random.default_rng(selection),
        value_rng=np.random.default_rng(values),
    )
    p.recipe_from_dict(asdict(result), limits=limits)
    return result
