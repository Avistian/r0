"""GP-bound prefixes reuse typed draws and the ordinary cumulative clamp fold."""

import json
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np

from r0.modules.priors.lib.causal_intervention_execution import intervention_execution
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.gp_chain_records import (
    GP_CHAIN_SOURCES,
    GPInterventionChain,
    GPInterventionChainStep,
)
from r0.modules.priors.lib.gp_column_population import GPColumnPopulation, realize_gp_columns
from r0.modules.priors.lib.gp_policy_admission import admit_gp_policy
from r0.modules.priors.lib.gp_policy_reference import realize_gp_policy_population
from r0.modules.priors.lib.gp_population_metadata_cost import retained_cost
from r0.modules.priors.lib.gp_root_dags import GPRootDAGRecipe
from r0.modules.priors.lib.gp_root_intervention import GPRootInterventionSource
from r0.modules.priors.lib.gp_root_intervention_decoding import decode_gp_intervention_source
from r0.modules.priors.lib.gp_root_intervention_metadata import (
    intervention_plan,
    intervention_source_metadata,
)
from r0.modules.priors.lib.intervention_chain_parameters import current_path
from r0.modules.priors.lib.intervention_chain_records import MAX_CHAIN_STEPS, ChainPolicyReceipt
from r0.modules.priors.lib.intervention_chain_runtime import fold_chain_runtime
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.root_populations import RootPopulations
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.typed_policy_sampling import sample_typed_policy_with_execution


def append_gp_chain(
    parent: GPRootInterventionSource | GPInterventionChain,
    request: TypedInterventionPolicyRequest,
    basis: str,
    streams: tuple[np.random.Generator, ...],
) -> GPInterventionChain:
    source = parent.source if isinstance(parent, GPInterventionChain) else parent
    if (
        type(source) not in GP_CHAIN_SOURCES
        or type(request) is not TypedInterventionPolicyRequest
        or basis not in ("origin", "current")
    ):
        raise ValueError("GP chain requires a complete GP source and explicit origin/current basis")
    steps = parent.steps if isinstance(parent, GPInterventionChain) else ()
    if len(steps) >= MAX_CHAIN_STEPS:
        raise ValueError("GP chain step limit exceeded")
    original = source if isinstance(source, GPRootDAGRecipe) else source.original
    if request.base.task != original.task:
        raise ValueError("GP chain must retain original rows, split and task controls")
    # Source planning remains bound to its exact original authored base. The
    # contextual basis is derived only from the verified prefix below.
    source_functions = tuple(
        n.function if isinstance(n, FunctionalCausalNode) else n.equation.function
        for n in original.base.nodes
    )
    source_laws = tuple(
        replace(
            law,
            path=current_path(
                json.loads(json.dumps(asdict(request.equations[law.node].function))),
                json.loads(json.dumps(asdict(source_functions[law.node]))),
                law.path,
            ),
        )
        for law in request.parameter_laws
    )
    source_request = replace(request, base=original.base, parameter_laws=source_laws)
    admit_gp_policy(asdict(source), asdict(source_request), request.limits, retained_prefix=steps)
    retained_cost((source, steps, request, source, steps), request.limits)
    graph, runtime = fold_chain_runtime(original.base, tuple(s.policy for s in steps))
    chosen = original.base if basis == "origin" else graph
    request = replace(request, base=chosen)
    execution = intervention_execution(runtime) if steps and basis == "current" else None
    active = steps[-1].population if steps else original.source
    reference: list[GPColumnPopulation] = []
    identities = set(intervention_source_metadata(asdict(source), request.limits).identities)
    for step in steps:
        identities.add((step.population.seed, step.population.task_id))
        if step.reference_population is not None:
            identities.add((step.reference_population.seed, step.reference_population.task_id))

    def roots(seed: int) -> RootPopulations:
        if request.bounds_lifecycle == "source-reference-population":
            population = original.source if basis == "origin" else active
        else:
            if (seed, request.reference_task_id) in identities:
                raise ValueError(
                    "GP chain independent reference identity collides with retained lineage"
                )
            _, population, context, _ = realize_gp_policy_population(
                source, source_request, seed=seed
            )
            reference.append(population)
            return context
        reference.append(population)
        return replace(original, source=population).context()

    policy = sample_typed_policy_with_execution(
        request,
        selection_rng=streams[0],
        value_rng=streams[1],
        calibration_rng=streams[2],
        reference_execution=execution,
        reference_roots=roots,
    )
    population = active
    if request.mode == "population":
        plan = replace(policy.runtime, base=original.base)
        metadata, _, seed, task_id = intervention_plan(
            asdict(source), asdict(plan), limits=request.limits
        )
        if any(
            s.policy.request.bounds_lifecycle == "independent-calibration-r0"
            and s.reference_population is not None
            and (s.reference_population.seed, s.reference_population.task_id) == (seed, task_id)
            for s in steps
        ) or (
            request.bounds_lifecycle == "independent-calibration-r0"
            and any((p.seed, p.task_id) == (seed, task_id) for p in reference)
        ):
            raise ValueError(
                "GP chain fresh population identity collides with a retained reference"
            )
        population = realize_gp_columns(metadata.request, seed=seed, task_id=task_id)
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
        if isinstance(parent, GPInterventionChain)
        else record_fingerprint(asdict(source))
    )
    result = GPInterventionChain(
        source,
        (
            *steps,
            GPInterventionChainStep(
                parent_id, basis, receipt, reference[0] if reference else None, population
            ),
        ),
    )
    retained_cost(result, request.limits)
    retained_cost(result, source.limits)
    fold_chain_runtime(original.base, tuple(s.policy for s in result.steps))
    return result


def sample_gp_intervention_chain(
    parent: GPRootInterventionSource | GPInterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: str = "current",
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> GPInterventionChain:
    if type(request) is not TypedInterventionPolicyRequest:
        raise ValueError("GP chain requires explicit typed policy controls")
    if isinstance(parent, GPInterventionChain):
        from r0.modules.priors.lib.gp_chain_decoding import gp_chain_from_dict

        parent = gp_chain_from_dict(asdict(parent), limits=request.limits)
    else:
        if type(parent) not in GP_CHAIN_SOURCES:
            raise ValueError(
                "GP chain requires a complete GP source; non-GP sources are unsupported"
            )
        parent = decode_gp_intervention_source(asdict(parent), limits=request.limits)
    streams = (selection_rng, value_rng, calibration_rng)
    if len({id(rng) for rng in streams}) != 3:
        raise ValueError("GP chain sampling requires three distinct streams")
    staged = tuple(
        snapshot_generator(rng, byte_limit=request.raw_limits.state_bytes).restore(
            byte_limit=request.raw_limits.state_bytes
        )
        for rng in streams
    )
    result = append_gp_chain(parent, request, basis, staged)
    for original, finished in zip(streams, staged, strict=True):
        original.bit_generator.state = deepcopy(finished.bit_generator.state)
    return result
