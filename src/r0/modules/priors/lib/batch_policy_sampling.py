"""Atomic node selection and quantiles from verified original batch populations."""

from dataclasses import asdict

import numpy as np

from r0.modules.priors.lib.batch_graph_task import batch_graph_recipe_from_dict
from r0.modules.priors.lib.batch_policy_admission import admit_batch_policy_request
from r0.modules.priors.lib.batch_policy_records import (
    BatchInterventionPolicyRequest,
    BatchPolicyBounds,
    SampledBatchPolicy,
)
from r0.modules.priors.lib.causal_intervention_records import HardIntervention
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions, recorded_draw
from r0.modules.priors.lib.typed_batch_task import typed_batch_recipe_from_dict


def sample_batch_intervention_policy(
    request: BatchInterventionPolicyRequest,
    *,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
) -> SampledBatchPolicy:
    if type(request) is not BatchInterventionPolicyRequest:
        raise ValueError("batch policy sampling requires its explicit request")
    _, _, _, _, cap, budget = admit_batch_policy_request(asdict(request), limits=request.limits)
    source_data = asdict(request.source)
    decode = (
        typed_batch_recipe_from_dict
        if request.source.version == "actual-typed-batch-graph-recipe-v1"
        else batch_graph_recipe_from_dict
    )
    decode(source_data, limits=cap)
    callers = {"selection": selection_rng, "values": value_rng}
    ledger = RawDrawLedger(limits=budget)
    with raw_transactions(callers, ledger) as (streams, capture):
        assert capture is not None
        initial = tuple(
            snapshot_generator(r, byte_limit=budget.state_bytes) for r in streams.values()
        )
        order = recorded_draw(
            streams["selection"],
            capture,
            owner=("batch-policy",),
            role="eligible-permutation",
            distribution="permutation",
            shape=(len(request.eligible),),
            parameters=(("count", len(request.eligible)),),
        )
        selected = tuple(request.eligible[int(i)] for i in order[: request.selected_count])
        bounds: list[BatchPolicyBounds] = []
        changes: list[HardIntervention] = []
        for i, address in enumerate(request.locations):
            if address.node not in selected:
                continue
            stage = "readout" if address.location == "readout" else "state"
            values = np.asarray(getattr(request.source.batch.nodes[address.node], stage))[
                :, address.channels
            ]
            lo, hi = values.min(0), values.max(0)
            u = recorded_draw(
                streams["values"],
                capture,
                owner=("batch-policy", f"location:{i}"),
                role="bound-quantile",
                distribution="random",
                shape=(len(address.channels),),
            )
            value = (1 - u) * lo + u * hi
            if not np.isfinite(value).all():
                raise ValueError("nonfinite batch policy; no retries")
            bounds.append(
                BatchPolicyBounds(
                    i, stage, tuple(float(v) for v in lo), tuple(float(v) for v in hi)
                )
            )
            changes.append(
                HardIntervention(
                    address.node,
                    address.channels,
                    tuple(float(v) for v in value),
                    location=address.location,
                )
            )
        result = SampledBatchPolicy(
            request,
            selected,
            tuple(bounds),
            tuple(changes),
            initial,
            tuple(snapshot_generator(r, byte_limit=budget.state_bytes) for r in streams.values()),
            capture.freeze(),
        )
        _ = result.runtime
        observation_metadata_cost(asdict(result), cap)
        return result
