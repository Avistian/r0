"""Accepted I2 proposals with typed widths and frozen categorical mechanisms."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from r0.modules.priors.lib.cauchy_graph import CauchyGraphPrior
from r0.modules.priors.lib.converted_graph_materialization import materialize_converted_tail
from r0.modules.priors.lib.converted_graph_planning import plan_converted_tail
from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.i2_geometry import I2GeometryRequest, accepted_geometry_request
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest, SampledI2GraphProposals
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph


@dataclass(frozen=True, slots=True)
class I2ConvertedGeometryRequest:
    proposals: I2GraphProposalRequest
    geometry: ConvertedGraphRequest
    version: str = "i2-converted-geometry-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "i2-converted-geometry-request-v1"
            or type(self.proposals) is not I2GraphProposalRequest
            or type(self.geometry) is not ConvertedGraphRequest
        ):
            raise ValueError("I2 typed continuation requires exact frozen controls")
        self.proposals.__post_init__()
        self.geometry.__post_init__()
        p, g = self.proposals, self.geometry
        if g.categorical_policy != "shared" or not exact_frozen_equal(
            (
                g.topology,
                g.geometry().groups,
                g.subsample,
                g.mode,
                g.global_policy,
                g.limits,
                g.raw_limits,
            ),
            (
                CauchyGraphPrior(p.max_nodes, p.offset),
                p.groups,
                p.subsample,
                p.mode,
                p.global_policy,
                p.limits,
                p.raw_limits,
            ),
        ):
            raise ValueError("typed I2 geometry differs from shared proposal controls")

    @property
    def limits(self):
        return self.proposals.limits

    @property
    def task(self):
        return self.geometry.task()


def converted_i2_tail(
    request: I2ConvertedGeometryRequest,
    proposals: SampledI2GraphProposals,
    initial: tuple[GeneratorSnapshot, ...],
):
    selected = proposals.selected
    if selected is None:
        raise ValueError("exhausted typed I2 proposal has no geometry")
    # Reuse the aggregate proposal evidence accounting, then retain typed controls.
    plain = I2GeometryRequest(request.proposals, request.geometry.geometry())
    budget = accepted_geometry_request(plain, proposals, initial)
    converted = replace(
        request.geometry,
        topology=selected.topology.prior,
        limits=budget.limits,
        raw_limits=budget.raw_limits,
    )
    named = proposals.final[0].restore(byte_limit=request.proposals.raw_limits.state_bytes)
    context = proposals.continuation_context(named)
    plan = plan_converted_tail(converted, context, selected.topology, selected.observations)
    return (
        converted,
        plan,
        context.freeze_registry(),
        snapshot_generator(named, byte_limit=request.proposals.raw_limits.state_bytes),
    )


@dataclass(frozen=True, slots=True)
class SampledI2ConvertedGeometry:
    request: I2ConvertedGeometryRequest
    proposals: SampledI2GraphProposals
    graph: SampledConvertedGraph | None
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    seed: int
    task_id: int
    version: str = "sampled-i2-converted-geometry-v1"

    @property
    def accepted(self):
        return self.proposals.accepted

    @property
    def exhausted(self):
        return self.proposals.exhausted

    @property
    def task(self):
        return self.request.task

    @property
    def limits(self):
        return self.request.limits

    def validate_custody(self) -> None:
        from r0.modules.priors.lib.i2_converted_output import i2_converted_from_dict

        i2_converted_from_dict(asdict(self), limits=self.limits)


def sample_i2_converted_geometry(
    request: I2ConvertedGeometryRequest,
    *,
    seed: int,
    task_id: int,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
):
    if type(request) is not I2ConvertedGeometryRequest or any(
        type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)
    ):
        raise ValueError("typed I2 requires exact controls and task identity")
    request.__post_init__()
    with raw_transactions(
        {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}, None
    ) as (streams, _):
        initial = tuple(
            snapshot_generator(r, byte_limit=request.proposals.raw_limits.state_bytes)
            for r in streams.values()
        )
        proposals = sample_i2_graph_proposals(
            request.proposals, named_rng=streams["named"], raw_rng=streams["raw"]
        )
        graph = None
        if proposals.accepted:
            converted, plan, registry, named_final = converted_i2_tail(request, proposals, initial)
            streams["named"].bit_generator.state = named_final.restore(
                byte_limit=request.proposals.raw_limits.state_bytes
            ).bit_generator.state
            graph = materialize_converted_tail(
                converted, plan, registry, streams, (*proposals.final, *initial[2:]), enclosed=True
            )
        final = tuple(
            snapshot_generator(r, byte_limit=request.proposals.raw_limits.state_bytes)
            for r in streams.values()
        )
        result = SampledI2ConvertedGeometry(
            request, proposals, graph, initial, final, seed, task_id
        )
        function_record_cost(result, request.limits)
        result.validate_custody()
        return result
