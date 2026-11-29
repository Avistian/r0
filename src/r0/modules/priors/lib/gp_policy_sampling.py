"""Atomic GP-aware hard selection and explicit soft-parameter resampling."""

from dataclasses import asdict

import numpy as np

from r0.modules.priors.lib.causal_intervention_records import (
    CausalInterventionRecipe,
    SoftIntervention,
)
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.gp_policy_admission import admit_gp_policy
from r0.modules.priors.lib.gp_policy_records import SampledGPRootPolicy
from r0.modules.priors.lib.gp_policy_reference import realize_gp_policy_reference
from r0.modules.priors.lib.gp_population_metadata_cost import retained_cost
from r0.modules.priors.lib.gp_root_intervention import (
    GPRootInterventionSource,
    intervene_gp_root_dag,
)
from r0.modules.priors.lib.gp_root_intervention_decoding import decode_gp_intervention_source
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions, recorded_draw
from r0.modules.priors.lib.typed_policy_locations import PolicyClamp
from r0.modules.priors.lib.typed_policy_parameters import resample_typed_function
from r0.modules.priors.lib.typed_policy_records import TypedInterventionBounds
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
)


def sample_gp_intervention_policy(
    source: GPRootInterventionSource,
    request: TypedInterventionPolicyRequest,
    *,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> SampledGPRootPolicy:
    if type(request) is not TypedInterventionPolicyRequest:
        raise ValueError("GP policy requires explicit typed controls")
    admit_gp_policy(asdict(source), asdict(request), request.limits)
    source = decode_gp_intervention_source(asdict(source), limits=request.limits)
    request = typed_intervention_policy_request_from_dict(asdict(request), limits=request.limits)
    ledger = RawDrawLedger(limits=request.raw_limits)
    streams = {"selection": selection_rng, "values": value_rng, "calibration": calibration_rng}
    with raw_transactions(streams, ledger) as (staged, capture):
        assert capture is not None
        initial = tuple(
            snapshot_generator(staged[k], byte_limit=request.raw_limits.state_bytes)
            for k in streams
        )
        order = recorded_draw(
            staged["selection"],
            capture,
            owner=("gp-policy",),
            role="eligible-permutation",
            distribution="permutation",
            shape=(len(request.eligible),),
            parameters=(("count", len(request.eligible)),),
        )
        selected = tuple(request.eligible[int(i)] for i in order[: request.selected_count])
        reference = None
        bounds: list[TypedInterventionBounds] = []
        changes: list[PolicyClamp | SoftIntervention] = []
        if request.kind == "hard":
            numeric = any(not a.vocabulary(request.graph.nodes[a.node]) for a in request.locations)
            if numeric:
                seed = request.reference_seed
                if request.bounds_lifecycle == "independent-calibration-r0":
                    seed = int(
                        recorded_draw(
                            staged["calibration"],
                            capture,
                            owner=("gp-policy",),
                            role="calibration-seed",
                            distribution="integers",
                            shape=(1,),
                            parameters=(("high", 2**63 - 1),),
                        )[0]
                    )
                reference = realize_gp_policy_reference(source, request, seed=seed)
            for i, address in enumerate(request.locations):
                if address.node not in selected:
                    continue
                node = request.graph.nodes[address.node]
                vocabulary = address.vocabulary(node)
                if vocabulary:
                    u = float(
                        recorded_draw(
                            staged["values"],
                            capture,
                            owner=("gp-policy", f"location:{i}"),
                            role="category-quantile-r0",
                            distribution="random",
                            shape=(1,),
                        )[0]
                    )
                    probabilities = np.asarray(
                        address.probabilities or (1.0 / len(vocabulary),) * len(vocabulary)
                    )
                    cumulative = probabilities.cumsum()
                    cumulative[-1] = 1.0
                    category = vocabulary[int(np.searchsorted(cumulative, u, side="right"))]
                    changes.append(address.clamp(node, category=category))
                else:
                    assert reference is not None
                    values = np.asarray(reference.values[i], dtype=np.float64)
                    lo, hi = values.min(axis=0), values.max(axis=0)
                    u = recorded_draw(
                        staged["values"],
                        capture,
                        owner=("gp-policy", f"location:{i}"),
                        role="bound-quantile",
                        distribution="random",
                        shape=(len(lo),),
                    )
                    realized = (1 - u) * lo + u * hi
                    if not np.isfinite(realized).all():
                        raise ValueError("nonfinite GP policy clamp; no retry")
                    bounds.append(
                        TypedInterventionBounds(
                            i, tuple(float(x) for x in lo), tuple(float(x) for x in hi)
                        )
                    )
                    changes.append(address.clamp(node, tuple(float(x) for x in realized)))
        else:
            changes.extend(
                SoftIntervention(i, function=resample_typed_function(request, i, staged, capture))
                for i in selected
            )
        change = CausalInterventionRecipe(
            request.base, tuple(changes), request.mode, request.population
        )
        runtime = intervene_gp_root_dag(source, change, limits=request.limits)
        final = tuple(
            snapshot_generator(staged[k], byte_limit=request.raw_limits.state_bytes)
            for k in streams
        )
        result = SampledGPRootPolicy(
            source,
            request,
            selected,
            tuple(bounds),
            reference,
            runtime,
            initial,
            final,
            capture.freeze(),
            request.limits,
        )
        retained_cost(result, request.limits)
    return result
