"""Append and replay policy prefixes using the existing typed sampling algorithm."""

from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np

from r0.modules.priors.lib.causal_intervention_execution import intervention_execution
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.intervention_chain_records import (
    MAX_CHAIN_STEPS,
    ORIGIN_TYPES,
    ChainOrigin,
    ChainPolicyReceipt,
    InterventionChain,
    InterventionChainStep,
)
from r0.modules.priors.lib.intervention_chain_runtime import chain_runtime
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.typed_policy_sampling import sample_typed_policy_with_execution


def append_policy(
    parent: ChainOrigin | InterventionChain,
    request: TypedInterventionPolicyRequest,
    basis: str,
    streams: tuple[np.random.Generator, ...],
) -> InterventionChain:
    origin = parent.origin if isinstance(parent, InterventionChain) else parent
    if type(origin) not in ORIGIN_TYPES or basis not in ("origin", "current"):
        raise ValueError(
            "chain requires an ordinary causal source and explicit origin/current basis"
        )
    steps = parent.steps if isinstance(parent, InterventionChain) else ()
    if len(steps) >= MAX_CHAIN_STEPS:
        raise ValueError("intervention chain step limit exceeded")
    parent_id = (
        parent.identity
        if isinstance(parent, InterventionChain)
        else record_fingerprint(asdict(origin))
    )
    graph, runtime = (
        chain_runtime(parent) if isinstance(parent, InterventionChain) else (origin, None)
    )
    selected = origin if basis == "origin" else graph
    if request.base.task != origin.task:
        raise ValueError("chain policies must preserve original rows, split and task controls")
    request = replace(request, base=selected)
    execution = (
        intervention_execution(runtime) if runtime is not None and basis == "current" else None
    )
    policy = sample_typed_policy_with_execution(
        request,
        selection_rng=streams[0],
        value_rng=streams[1],
        calibration_rng=streams[2],
        reference_execution=execution,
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
    result = InterventionChain(origin, (*steps, InterventionChainStep(parent_id, basis, receipt)))
    admit_function_metadata(asdict(result), request.limits)
    admit_function_metadata(asdict(result), origin.limits)
    chain_runtime(result)
    return result


def sample_intervention_chain(
    parent: ChainOrigin | InterventionChain,
    request: TypedInterventionPolicyRequest,
    *,
    basis: str = "current",
    selection_rng: np.random.Generator,
    value_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
) -> InterventionChain:
    if isinstance(parent, InterventionChain):
        validate_chain(parent)
    streams = (selection_rng, value_rng, calibration_rng)
    if len({id(rng) for rng in streams}) != 3:
        raise ValueError("chain sampling requires three distinct streams")
    staged = tuple(
        snapshot_generator(rng, byte_limit=request.raw_limits.state_bytes).restore(
            byte_limit=request.raw_limits.state_bytes
        )
        for rng in streams
    )
    result = append_policy(parent, request, basis, staged)
    for original, finished in zip(streams, staged, strict=True):
        original.bit_generator.state = deepcopy(finished.bit_generator.state)
    return result


def validate_chain(chain: InterventionChain) -> None:
    parent: ChainOrigin | InterventionChain = chain.origin
    admit_function_metadata(asdict(chain), chain.origin.limits)
    for step in chain.steps:
        policy = step.policy
        if len(policy.initial) != 3:
            raise ValueError("chain step requires three policy streams")
        streams = tuple(
            s.restore(byte_limit=policy.request.raw_limits.state_bytes) for s in policy.initial
        )
        parent = append_policy(parent, policy.request, step.basis, streams)
        if not construction_matches(parent.steps[-1], asdict(step)):
            raise ValueError("chain policy differs from complete parent-bound replay")
