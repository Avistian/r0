"""Pinned I2 graph-proposal scope, distinct from accepted mechanism generation.

Source graph_lib/_dataset.py:9–53 and _base.py:43–85 at
9530bd65a7b806f6ad4f9f4335af745577e9d3cc. Ordered x/y groups, NumPy streams,
finite operational caps and existing named-policy arithmetic are explicit r0
adaptations; ancestor overlap is not empirical predictability or leakage proof.
"""

from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.cauchy_graph import CauchyGraph
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_observation_plans import FeatureGroup
from r0.modules.priors.lib.joint_observation_realization import JointObservationRealization
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.parameter_preferences import NumericalParameter
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits


@dataclass(frozen=True, slots=True)
class I2GraphProposalRequest:
    min_nodes: int = 2
    max_nodes: int = 32
    groups: tuple[FeatureGroup, ...] = (FeatureGroup("x", 2), FeatureGroup("y", 1))
    offset: float = 0.0
    subsample: bool = True
    filter_unpredictable_graphs: bool = False
    proposal_limit: int = 100
    mode: str = "meta"
    global_policy: str = "scalar-quantile-v1"
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "i2-9530bd6-graph-proposal-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "i2-9530bd6-graph-proposal-request-v1"
            or type(self.min_nodes) is not int
            or type(self.max_nodes) is not int
            or not 1 <= self.min_nodes <= self.max_nodes < 2**31
            or type(self.groups) is not tuple
            or len(self.groups) != 2
            or any(type(g) is not FeatureGroup for g in self.groups)
            or tuple(g.name for g in self.groups) != ("x", "y")
            or not finite_number(self.offset)
            or type(self.subsample) is not bool
            or type(self.filter_unpredictable_graphs) is not bool
            or type(self.proposal_limit) is not int
            or not 1 <= self.proposal_limit <= 10000
            or self.mode not in ("meta", "local", "global")
            or self.global_policy not in ("scalar-quantile-v1", "strict-contract-v1")
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid I2 graph proposal request")
        self.limits.__post_init__()
        self.raw_limits.__post_init__()
        for group in self.groups:
            group.__post_init__()
        if (
            self.max_nodes > self.limits.nodes
            or self.max_nodes > self.limits.total_channels
            or sum(g.count for g in self.groups) > self.limits.total_channels
        ):
            raise ValueError("I2 proposal node/channel limit exceeded")

    @property
    def node_request(self) -> NumericalParameter:
        return NumericalParameter(
            "n_nodes",
            self.min_nodes,
            self.max_nodes + 1,
            scale="log",
            integer="source-clip-floor-v1",
        )


def inclusive_ancestors(
    parents: tuple[tuple[int, ...], ...], observed: tuple[int, ...]
) -> tuple[int, ...]:
    if (
        type(parents) is not tuple
        or not parents
        or type(observed) is not tuple
        or any(
            type(row) is not tuple
            or any(type(p) is not int or not 0 <= p < i for p in row)
            or row != tuple(sorted(set(row)))
            for i, row in enumerate(parents)
        )
        or any(type(i) is not int or not 0 <= i < len(parents) for i in observed)
    ):
        raise ValueError("ancestry requires an ordered forward DAG and valid observations")
    reached = set(observed)
    for node in reversed(range(len(parents))):
        if node in reached:
            reached.update(parents[node])
    return tuple(sorted(reached))


@dataclass(frozen=True, slots=True)
class I2GraphProposal:
    nodes: int
    topology: CauchyGraph
    observations: JointObservationRealization
    x_ancestors: tuple[int, ...]
    y_ancestors: tuple[int, ...]
    accepted: bool
    reason: str


@dataclass(frozen=True, slots=True)
class SampledI2GraphProposals:
    request: I2GraphProposalRequest
    proposals: tuple[I2GraphProposal, ...]
    registry: JointOperationRegistry
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    version: str = "sampled-i2-graph-proposals-v1"

    @property
    def accepted(self) -> bool:
        return self.proposals[-1].accepted

    @property
    def exhausted(self) -> bool:
        return not self.accepted

    @property
    def selected(self) -> I2GraphProposal | None:
        return self.proposals[-1] if self.accepted else None

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.i2_graph_proposal_sampling import realize_i2_graph_proposals

        if (
            self.version != "sampled-i2-graph-proposals-v1"
            or type(self.request) is not I2GraphProposalRequest
            or type(self.proposals) is not tuple
            or not 1 <= len(self.proposals) <= self.request.proposal_limit
            or any(type(p) is not I2GraphProposal for p in self.proposals)
            or type(self.initial) is not tuple
            or type(self.final) is not tuple
            or len(self.initial) != 2
            or len(self.final) != 2
            or any(type(s) is not GeneratorSnapshot for s in (*self.initial, *self.final))
        ):
            raise ValueError("invalid retained I2 proposal envelope")
        self.request.__post_init__()
        count, storage = function_record_cost(self, self.request.limits)
        if (
            count > self.request.limits.parameters
            or 4 * storage > self.request.limits.working_bytes
        ):
            raise ValueError("I2 proposal aggregate limit exceeded")
        streams = [s.restore(byte_limit=self.request.raw_limits.state_bytes) for s in self.initial]
        expected = realize_i2_graph_proposals(
            self.request, named_rng=streams[0], raw_rng=streams[1]
        )
        if not exact_frozen_equal(self, expected):
            raise ValueError("I2 proposals differ from complete retained replay")

    def continuation_context(self, rng: np.random.Generator) -> JointSamplingContext:
        """Resume the same preference scope; never reseed accepted mechanisms."""
        self.validate_replay()
        if not self.accepted:
            raise ValueError("exhausted I2 proposals have no accepted mechanism continuation")
        if not exact_frozen_equal(
            snapshot_generator(rng, byte_limit=self.request.raw_limits.state_bytes), self.final[0]
        ):
            raise ValueError("I2 continuation RNG differs from retained final named state")
        return JointSamplingContext.from_registry(self.registry, rng)
