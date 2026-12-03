"""Prospective GP source, reference and sampled policy admission before draws."""

from dataclasses import asdict, fields, replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_column_decoding import gp_payload_equal
from r0.modules.priors.lib.gp_population_metadata_cost import (
    MetadataCost,
    population_metadata_cost,
    retained_cost,
)
from r0.modules.priors.lib.gp_root_intervention_metadata import intervention_source_metadata
from r0.modules.priors.lib.gp_root_query_metadata import admit_query_envelope
from r0.modules.priors.lib.typed_policy_planning import admit_typed_record
from r0.modules.priors.lib.typed_policy_request_decoding import typed_request_metadata


def admit_gp_policy(
    source: Any,
    request: dict[str, Any],
    limits: CausalLimits,
    *,
    retained_prefix: object | None = None,
):
    held = retained_cost(
        (source, request) if retained_prefix is None else (source, request, retained_prefix), limits
    )
    cap = CausalLimits(**request["limits"])
    if any(getattr(cap, f.name) > getattr(limits, f.name) for f in fields(CausalLimits)):
        raise ValueError("GP policy declared limits exceed caller limits")
    metadata = intervention_source_metadata(source, cap)
    if not gp_payload_equal(asdict(cap), asdict(metadata.limits)):
        raise ValueError("GP policy must use the source's effective limits")
    if not gp_payload_equal(request["base"], metadata.current["base"]):
        raise ValueError("GP policy must retain its exact original authored graph")
    typed_request_metadata(request, limits=cap)
    policy = admit_typed_record(request, cap)
    reference_request = metadata.request
    if request["kind"] == "hard":
        reference_request = replace(metadata.request, rows=request["reference_rows"])
        if request["bounds_lifecycle"] == "source-reference-population":
            original = metadata.current["source"]
            if (
                request["reference_seed"],
                request["reference_task_id"],
                request["reference_rows"],
            ) != (
                original["seed"],
                original["task_id"],
                metadata.request.rows,
            ):
                raise ValueError("GP policy source reference requires original identity and rows")
    future = population_metadata_cost(reference_request)
    query = population_metadata_cost(metadata.request)
    # Reserve four copies of the retained source/request across the policy,
    # reference and intervention, both future populations and the typed raw ledger.
    cost = MetadataCost(
        4 * held.numbers + future.numbers + query.numbers + policy["parameters"],
        4 * held.storage + future.storage + query.storage,
        4 * held.nodes + future.nodes + query.nodes,
        max(held.depth, future.depth, query.depth) + 3,
    )
    # Reference generation and intervention generation run sequentially. Retain
    # both populations' metadata throughout, but admit each transient GP phase
    # separately. The typed budget is workspace, not serialized metadata.
    for future_request in (reference_request, metadata.request):
        phase = admit_query_envelope(
            cost, metadata.populations + ((future_request, metadata.base),), cap
        )
        if phase["estimated_working_bytes"] + policy["estimated_working_bytes"] > min(
            cap.working_bytes, request["raw_limits"]["working_bytes"]
        ):
            raise ValueError("GP policy combined phase workspace exceeds limits")
    return metadata
