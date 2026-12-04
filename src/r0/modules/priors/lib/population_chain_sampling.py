"""Atomic source-bound row-policy prefixes use actual forest stages as reference values."""

from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np

from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.intervention_chain_records import MAX_CHAIN_STEPS, ChainPolicyReceipt
from r0.modules.priors.lib.intervention_chain_runtime import fold_chain_runtime
from r0.modules.priors.lib.population_chain_records import (
    PopulationInterventionChain,
    PopulationInterventionChainStep,
)
from r0.modules.priors.lib.population_chain_runtime import (
    evaluate_population_chain,
    population_chain_arrays,
)
from r0.modules.priors.lib.population_policy_records import SOURCE_TYPES, PopulationPolicySource
from r0.modules.priors.lib.recursive_population_graph_intervention import (
    realize_population_graph_samples,
)
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.typed_policy_sampling import sample_typed_policy_with_execution


def append_population_chain(
    parent: PopulationPolicySource | PopulationInterventionChain,
    request: TypedInterventionPolicyRequest,
    basis: str,
    streams: tuple[np.random.Generator, ...],
) -> PopulationInterventionChain:
    source = parent.source if isinstance(parent, PopulationInterventionChain) else parent
    if type(source) not in SOURCE_TYPES or basis not in ("origin", "current"):
        raise ValueError("Row chain requires a whole source and origin/current basis")
    steps = parent.steps if isinstance(parent, PopulationInterventionChain) else ()
    if len(steps) >= MAX_CHAIN_STEPS:
        raise ValueError("Row chain step limit exceeded")
    original = source if isinstance(source, RecursivePopulationGraph) else source.original
    if request.base.task != original.task:
        raise ValueError("Row chain requires original rows, split and task controls")
    if request.kind == "hard" and (
        request.bounds_lifecycle != "source-reference-population"
        or (request.reference_seed, request.reference_task_id, request.reference_rows)
        != (original.seed, original.task_id, original.task.rows)
    ):
        raise ValueError("Row chain bounds require complete original row identity")
    if any(law.node in {b.node for b in original.bindings} for law in request.parameter_laws):
        raise ValueError("Row chain soft laws cannot edit forest placeholders or refit forests")
    admit_function_metadata(
        (asdict(source), asdict(parent), asdict(parent), asdict(request)), request.limits
    )
    policies = tuple(s.policy for s in steps)
    graph, _ = fold_chain_runtime(original.request.base, policies)
    request = replace(request, base=original.request.base if basis == "origin" else graph)
    active = steps[-1].samples if steps else tuple(b.sample for b in original.bindings)

    def reference():
        evaluation, _ = evaluate_population_chain(
            original,
            () if basis == "origin" else policies,
            tuple(b.sample for b in original.bindings) if basis == "origin" else active,
        )
        return population_chain_arrays(request, evaluation.context.stages)

    policy = sample_typed_policy_with_execution(
        request,
        selection_rng=streams[0],
        value_rng=streams[1],
        calibration_rng=streams[2],
        reference_values=reference,
    )
    samples = (
        realize_population_graph_samples(original, "population", request.population)
        if request.mode == "population"
        else active
    )
    receipt = ChainPolicyReceipt(
        policy.request,
        policy.selected,
        policy.bounds,
        policy.reference_seed,
        policy.runtime,
        policy.initial,
        policy.final,
        policy.raw,
        policy.reference_raw,
    )
    parent_id = (
        parent.identity
        if isinstance(parent, PopulationInterventionChain)
        else record_fingerprint(asdict(source))
    )
    result = PopulationInterventionChain(
        source, (*steps, PopulationInterventionChainStep(parent_id, basis, receipt, samples))
    )
    admit_function_metadata(asdict(result), request.limits)
    admit_function_metadata(asdict(result), source.limits)
    evaluate_population_chain(original, (*policies, receipt), samples)
    return result


def sample_population_intervention_chain(
    parent: PopulationPolicySource | PopulationInterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: str = "current",
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> PopulationInterventionChain:
    from r0.modules.priors.lib.generate import recipe_from_dict

    if type(request) is not TypedInterventionPolicyRequest:
        raise ValueError("Row chain requires explicit typed policy controls")
    if type(parent) not in (*SOURCE_TYPES, PopulationInterventionChain):
        raise ValueError("Row chain requires a complete row-owned source or prefix")
    decoded = recipe_from_dict(asdict(parent), limits=request.limits)
    assert isinstance(decoded, (*SOURCE_TYPES, PopulationInterventionChain))
    streams = (selection_rng, value_rng, calibration_rng)
    if len({id(rng) for rng in streams}) != 3:
        raise ValueError("Row chain sampling requires three distinct streams")
    staged = tuple(
        snapshot_generator(rng, byte_limit=request.raw_limits.state_bytes).restore(
            byte_limit=request.raw_limits.state_bytes
        )
        for rng in streams
    )
    result = append_population_chain(decoded, request, basis, staged)
    for original, finished in zip(streams, staged, strict=True):
        original.bit_generator.state = deepcopy(finished.bit_generator.state)
    return result
