"""Atomic sampled surgery on actual retained row-owned population stages."""

from dataclasses import asdict

import numpy as np

from r0.modules.priors.lib.calibrated_population_intervention import intervene_calibrated_population
from r0.modules.priors.lib.causal_intervention_records import (
    CausalInterventionRecipe,
    SoftIntervention,
)
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.native_causal import NativeCausalRecipe
from r0.modules.priors.lib.native_vector_records import NativeVectorRecipe
from r0.modules.priors.lib.population_policy_records import (
    SOURCE_TYPES,
    PopulationPolicySource,
    SampledPopulationPolicy,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions, recorded_draw
from r0.modules.priors.lib.recursive_population_graph_intervention import (
    intervene_recursive_population_graph,
)
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.typed_policy_admission import admit_typed_policy
from r0.modules.priors.lib.typed_policy_locations import PolicyClamp
from r0.modules.priors.lib.typed_policy_parameters import resample_typed_function
from r0.modules.priors.lib.typed_policy_records import TypedInterventionBounds
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest


def sample_population_intervention_policy(
    source: PopulationPolicySource,
    request: TypedInterventionPolicyRequest,
    *,
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> SampledPopulationPolicy:
    if type(source) not in SOURCE_TYPES or type(request) is not TypedInterventionPolicyRequest:
        raise ValueError(
            "Policy requires a row-owned population graph or its retained calibration/query"
        )
    original = source if isinstance(source, RecursivePopulationGraph) else source.original
    if not exact_frozen_equal(request.base, original.request.base):
        raise ValueError("Population policy requires the exact original authored base")
    if request.kind == "hard" and (
        request.bounds_lifecycle != "source-reference-population"
        or (request.reference_seed, request.reference_task_id, request.reference_rows)
        != (original.seed, original.task_id, original.task.rows)
    ):
        raise ValueError("Population policy bounds require the original complete source reference")
    replaced = {binding.node for binding in original.bindings}
    if request.kind == "soft" and any(law.node in replaced for law in request.parameter_laws):
        raise ValueError(
            "Soft laws cannot edit row-forest placeholders; refitting is not supported"
        )
    admit_typed_policy(request)
    # Conservative whole-source custody reservation precedes any replay or policy draw.
    admit_function_metadata(
        (asdict(source), asdict(source), asdict(source), asdict(request)), request.limits
    )
    from r0.modules.priors.lib.generate import recipe_from_dict

    decoded = recipe_from_dict(asdict(source), limits=request.limits)
    assert isinstance(decoded, SOURCE_TYPES)
    source = decoded
    original = source if isinstance(source, RecursivePopulationGraph) else source.original
    stages = original.replay(limits=request.limits).context.stages if request.kind == "hard" else {}
    streams = {"selection": selection_rng, "values": value_rng, "calibration": calibration_rng}
    ledger = RawDrawLedger(limits=request.raw_limits)
    with raw_transactions(streams, ledger) as (staged, capture):
        assert capture is not None
        initial = tuple(
            snapshot_generator(staged[k], byte_limit=request.raw_limits.state_bytes)
            for k in streams
        )
        order = recorded_draw(
            staged["selection"],
            capture,
            owner=("row-population-policy",),
            role="eligible-permutation",
            distribution="permutation",
            shape=(len(request.eligible),),
            parameters=(("count", len(request.eligible)),),
        )
        selected = tuple(request.eligible[int(i)] for i in order[: request.selected_count])
        changes: list[PolicyClamp | SoftIntervention] = []
        bounds: list[TypedInterventionBounds] = []
        if request.kind == "hard":
            for i, address in enumerate(request.locations):
                if address.node not in selected:
                    continue
                node = request.graph.nodes[address.node]
                vocabulary = address.vocabulary(node)
                u = recorded_draw(
                    staged["values"],
                    capture,
                    owner=("row-population-policy", f"location:{i}"),
                    role="category-quantile" if vocabulary else "bound-quantile",
                    distribution="random",
                    shape=(
                        1
                        if vocabulary
                        or isinstance(request.graph, (NativeCausalRecipe, NativeVectorRecipe))
                        else len(address.channels),
                    ),
                )
                if vocabulary:
                    probabilities = np.asarray(
                        address.probabilities or (1.0 / len(vocabulary),) * len(vocabulary)
                    )
                    cumulative = probabilities.cumsum()
                    cumulative[-1] = 1.0
                    changes.append(
                        address.clamp(
                            node,
                            category=vocabulary[
                                int(np.searchsorted(cumulative, float(u[0]), side="right"))
                            ],
                        )
                    )
                    continue
                stage = stages[address.node]
                if isinstance(request.graph, NativeVectorRecipe):
                    values = stage[f"value:{address.variable}"][:, None]
                elif isinstance(request.graph, NativeCausalRecipe):
                    values = stage["readout"]
                else:
                    values = stage["readout" if address.location == "readout" else "state"][
                        :, address.channels
                    ]
                lo, hi = values.min(dim=0).values, values.max(dim=0).values
                realized = (1 - u) * lo.numpy() + u * hi.numpy()
                if not np.isfinite(realized).all():
                    raise ValueError("Nonfinite population policy clamp; no retry")
                bounds.append(
                    TypedInterventionBounds(
                        i, tuple(float(v) for v in lo), tuple(float(v) for v in hi)
                    )
                )
                changes.append(address.clamp(node, tuple(float(v) for v in realized)))
        else:
            changes.extend(
                SoftIntervention(i, function=resample_typed_function(request, i, staged, capture))
                for i in selected
            )
        change = CausalInterventionRecipe(
            request.base, tuple(changes), request.mode, request.population
        )
        runtime = (
            intervene_recursive_population_graph(source, change)
            if isinstance(source, RecursivePopulationGraph)
            else intervene_calibrated_population(source, change)
        )
        final = tuple(
            snapshot_generator(staged[k], byte_limit=request.raw_limits.state_bytes)
            for k in streams
        )
        result = SampledPopulationPolicy(
            source,
            request,
            selected,
            tuple(bounds),
            record_fingerprint(asdict(source)),
            runtime,
            initial,
            final,
            capture.freeze(),
        )
        admit_function_metadata(asdict(result), request.limits)
    return result
