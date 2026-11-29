"""Shared named preferences across bounded I2 graph/observation proposals."""

import numpy as np

from r0.modules.priors.lib.cauchy_graph import CauchyGraphPrior, sample_cauchy_graph
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.i2_graph_proposals import (
    I2GraphProposal,
    I2GraphProposalRequest,
    SampledI2GraphProposals,
    inclusive_ancestors,
)
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_observation_plans import sample_joint_observations
from r0.modules.priors.lib.joint_observation_realization import materialize_joint_observations
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.raw_draw_capture import raw_transactions


def _reserve(
    request: I2GraphProposalRequest,
    proposals: tuple[I2GraphProposal, ...],
    context: JointSamplingContext,
) -> None:
    limits, raw_limits = request.limits, request.raw_limits
    count, storage = function_record_cost((request, proposals, context.freeze_registry()), limits)
    n, features = request.max_nodes, sum(g.count for g in request.groups)
    numbers = n * n + 2 * n + 1 + (2 * n if request.subsample else 0) + features
    records = tuple(r for p in proposals for r in (*p.topology.raw, *p.observations.raw))
    draws = 4 + 2 * (2 if request.subsample else 1)
    if (
        count + 8 * numbers + 512 > limits.parameters
        or 4 * storage + 512 * (numbers + 3 * n + 1) + 16 * 1024**2 > limits.working_bytes
    ):
        raise ValueError("I2 next proposal resource limit exceeded")
    if (
        len(records) + draws > raw_limits.draws
        or sum(len(r.values) for r in records) + numbers > raw_limits.numbers
        or 4 * storage + 512 * numbers + 4 * raw_limits.state_bytes > raw_limits.working_bytes
    ):
        raise ValueError("I2 proposal aggregate raw limit exceeded")


def realize_i2_graph_proposals(
    request: I2GraphProposalRequest, *, named_rng: np.random.Generator, raw_rng: np.random.Generator
) -> SampledI2GraphProposals:
    """Deterministic realization core; callers own publication/rollback boundary."""
    request.__post_init__()
    initial = tuple(
        snapshot_generator(r, byte_limit=request.raw_limits.state_bytes)
        for r in (named_rng, raw_rng)
    )
    context = JointSamplingContext(
        named_rng, mode=request.mode, global_policy=request.global_policy
    )
    proposals: list[I2GraphProposal] = []
    for index in range(request.proposal_limit):
        _reserve(request, tuple(proposals), context)
        with context.transaction(f"proposal:{index}:size") as operation:
            nodes = int(operation.numerical("nodes", request.node_request).values[0])
        topology = sample_cauchy_graph(
            CauchyGraphPrior(nodes, request.offset), rng=raw_rng, limits=request.limits
        )
        plan = sample_joint_observations(
            context,
            f"proposal:{index}:observations",
            nodes=nodes,
            groups=request.groups,
            subsample=request.subsample,
            limits=request.limits,
        )
        observations = materialize_joint_observations(
            plan, context.freeze(), rng=raw_rng, raw_limits=request.raw_limits
        )
        x = inclusive_ancestors(topology.parents, observations.assignments[0])
        y = inclusive_ancestors(topology.parents, observations.assignments[1])
        overlaps = bool(set(x).intersection(y))
        accepted = not request.filter_unpredictable_graphs or overlaps
        reason = (
            "disabled"
            if not request.filter_unpredictable_graphs
            else ("overlap" if overlaps else "no-overlap")
        )
        proposals.append(I2GraphProposal(nodes, topology, observations, x, y, accepted, reason))
        if accepted:
            break
    final = tuple(
        snapshot_generator(r, byte_limit=request.raw_limits.state_bytes)
        for r in (named_rng, raw_rng)
    )
    return SampledI2GraphProposals(
        request, tuple(proposals), context.freeze_registry(), initial, final
    )


def sample_i2_graph_proposals(
    request: I2GraphProposalRequest, *, named_rng: np.random.Generator, raw_rng: np.random.Generator
) -> SampledI2GraphProposals:
    if type(request) is not I2GraphProposalRequest:
        raise ValueError("I2 sampling requires exact proposal request")
    request.__post_init__()
    with raw_transactions({"named": named_rng, "raw": raw_rng}, None) as (streams, _):
        result = realize_i2_graph_proposals(
            request, named_rng=streams["named"], raw_rng=streams["raw"]
        )
        result.validate_replay()
        return result
