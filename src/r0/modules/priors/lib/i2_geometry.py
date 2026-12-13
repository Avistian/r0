"""I2 proposal scope composed with existing plain r0 geometry mechanisms.

The source proposal law is retained; downstream calibration/type policies remain
those explicitly authored in GeometryGraphRequest, not a full GraphSCM claim.
"""

from dataclasses import dataclass, replace

import numpy as np

from r0.modules.priors.lib import bounded_fanin
from r0.modules.priors.lib.bounded_activations import construction_policy
from r0.modules.priors.lib.cauchy_graph import CauchyGraphPrior
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.geometry_graph_request import GeometryGraphRequest
from r0.modules.priors.lib.geometry_graph_sampling import materialize_geometry_tail
from r0.modules.priors.lib.geometry_parent_request import GeometryParentRequest
from r0.modules.priors.lib.geometry_pipeline_request import GeometryPipelineRequest
from r0.modules.priors.lib.i2_frozen_payload import frozen_payload
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest, SampledI2GraphProposals
from r0.modules.priors.lib.i2_materialized_decoding import materialized_joint_graph_from_dict
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_graph_plans import sample_joint_graph_plan
from r0.modules.priors.lib.joint_pipeline_plans import sample_joint_pipeline
from r0.modules.priors.lib.joint_pipeline_realization import JointPipelineRealization
from r0.modules.priors.lib.joint_width_plans import JointWidthPlan, sample_joint_widths
from r0.modules.priors.lib.materialized_joint_graph import MaterializedJointGraph
from r0.modules.priors.lib.materialized_parent_graph import MaterializedParentGraph
from r0.modules.priors.lib.observation_channel_layout import (
    ObservationChannelLayout,
    allocate_observation_channels,
)
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits


@dataclass(frozen=True, slots=True)
class I2GeometryRequest:
    proposals: I2GraphProposalRequest
    geometry: GeometryGraphRequest
    version: str = "i2-proposed-geometry-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version
            != (
                "i2-parent-geometry-request-v3"
                if type(self) is I2ParentGeometryRequest
                else "i2-pipeline-geometry-request-v2"
                if type(self) is I2PipelineGeometryRequest
                else "i2-proposed-geometry-request-v1"
            )
            or type(self.proposals) is not I2GraphProposalRequest
            or type(self.geometry)
            is not (
                GeometryParentRequest
                if self.version == "i2-parent-geometry-request-v3"
                else GeometryPipelineRequest
                if self.version == "i2-pipeline-geometry-request-v2"
                else GeometryGraphRequest
            )
        ):
            raise ValueError("I2 integration requires exact plain geometry and proposal controls")
        self.proposals.__post_init__()
        self.geometry.__post_init__()
        if self.geometry.version == bounded_fanin.VERSION:
            raise ValueError("I2 selected proposal edges cannot use bounded fan-in")
        if self.geometry.categorical_policy != "shared":
            raise ValueError("I2 continuation requires shared categorical preferences")
        p, g = self.proposals, self.geometry
        if not exact_frozen_equal(
            (g.topology, g.groups, g.subsample, g.mode, g.global_policy, g.limits, g.raw_limits),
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
            raise ValueError("I2 geometry template differs from shared proposal controls")

    @property
    def limits(self):
        return self.proposals.limits


@dataclass(frozen=True, slots=True)
class I2PipelineGeometryRequest(I2GeometryRequest):
    version: str = "i2-pipeline-geometry-request-v2"


@dataclass(frozen=True, slots=True)
class I2ParentGeometryRequest(I2GeometryRequest):
    version: str = "i2-parent-geometry-request-v3"


def accepted_geometry_request(
    request: I2GeometryRequest,
    proposals: SampledI2GraphProposals,
    initial: tuple[GeneratorSnapshot, ...],
) -> GeometryGraphRequest:
    selected = proposals.selected
    if selected is None:
        raise ValueError("exhausted I2 proposal has no mechanism")
    count, storage = function_record_cost((request, proposals, initial), request.limits)
    parameters = request.limits.parameters - 4 * count - 128
    working = request.limits.working_bytes - 8 * storage - 8192
    if min(parameters, working) <= 0:
        raise ValueError("I2 proposal evidence exhausts mechanism budget")
    cap = replace(request.limits, parameters=parameters, working_bytes=working)
    records = tuple(r for p in proposals.proposals for r in (*p.topology.raw, *p.observations.raw))
    raw = request.proposals.raw_limits
    used_numbers = sum(len(r.values) for r in records)
    remaining = (
        raw.draws - len(records),
        raw.numbers - used_numbers,
        raw.working_bytes - 4 * storage - 96 * used_numbers - 4096 * len(records),
    )
    if min(remaining) <= 0:
        raise ValueError("I2 proposal evidence exhausts raw mechanism budget")
    # Geometry tail reserves another topology conservatively; no law is changed.
    raw_cap = RawDrawLimits(*remaining, state_bytes=raw.state_bytes)
    return replace(
        request.geometry, topology=selected.topology.prior, limits=cap, raw_limits=raw_cap
    )


def plan_i2_geometry_tail(
    request: I2GeometryRequest,
    proposals: SampledI2GraphProposals,
    initial: tuple[GeneratorSnapshot, ...],
):
    """Replay named geometry/mechanism plans only; no numerical mechanism fitting."""
    selected = proposals.selected
    if selected is None:
        raise ValueError("exhausted I2 proposal has no mechanism")
    named = proposals.final[0].restore(byte_limit=request.proposals.raw_limits.state_bytes)
    context = proposals.continuation_context(named)
    geometry = accepted_geometry_request(request, proposals, initial)
    layout = allocate_observation_channels(
        selected.observations,
        context.freeze(),
        converter_widths=tuple((1,) * g.count for g in geometry.groups),
    )
    widths = sample_joint_widths(
        context,
        "widths",
        converter_channels=layout.converter_channels,
        prior=geometry.width_prior,
        limits=geometry.limits,
    )
    cap = geometry.mechanism_limits(
        (selected.topology, selected.observations, layout, widths, initial)
    )
    graph_request = geometry.graph_request(selected.topology.parents, layout, widths, limits=cap)
    with construction_policy(geometry.version):
        plan = sample_joint_graph_plan(
            context,
            "graph",
            parents=selected.topology.parents,
            widths=widths.widths,
            calibration_rows=geometry.calibration_rows,
            root_prior=geometry.root_prior,
            function_prior=geometry.function_prior,
            limits=cap,
            composition=geometry.composition
            if isinstance(geometry, GeometryParentRequest)
            else None,
        )
    pipelines = ()
    if (
        isinstance(geometry, GeometryPipelineRequest | GeometryParentRequest)
        and geometry.pipeline_prior is not None
    ):
        groups = [[""] * count for count in layout.converter_channels]
        for group, spans in zip(geometry.groups, layout.spans, strict=True):
            for node, start, stop in spans:
                groups[node][start:stop] = [group.name] * (stop - start)
        pipelines = tuple(
            sample_joint_pipeline(
                context,
                f"pipeline:{i}",
                width=width,
                groups=tuple(groups[i]),
                prior=geometry.pipeline_prior,
            )
            for i, width in enumerate(widths.widths)
        )
    return (
        layout,
        widths,
        graph_request,
        plan,
        context.freeze_registry(),
        snapshot_generator(named, byte_limit=request.proposals.raw_limits.state_bytes),
        pipelines,
    )


@dataclass(frozen=True, slots=True)
class SampledI2Geometry:
    request: I2GeometryRequest
    proposals: SampledI2GraphProposals
    layout: ObservationChannelLayout | None
    widths: JointWidthPlan | None
    graph: MaterializedJointGraph | MaterializedParentGraph | None
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    version: str = "sampled-i2-proposed-geometry-v1"

    @property
    def accepted(self) -> bool:
        return self.proposals.accepted

    @property
    def exhausted(self) -> bool:
        return self.proposals.exhausted

    @property
    def runtime(self):
        if self.graph is None:
            raise ValueError("exhausted I2 proposals have no generated runtime")
        return self.graph.runtime

    @property
    def task(self):
        return self.request.geometry.task

    @property
    def limits(self):
        return self.request.limits

    def validate_custody(self) -> None:
        if (
            self.version
            != (
                "sampled-i2-parent-geometry-v3"
                if type(self) is SampledI2ParentGeometry
                else "sampled-i2-pipeline-geometry-v2"
                if type(self) is SampledI2PipelineGeometry
                else "sampled-i2-proposed-geometry-v1"
            )
            or type(self.request)
            is not (
                I2ParentGeometryRequest
                if type(self) is SampledI2ParentGeometry
                else I2PipelineGeometryRequest
                if type(self) is SampledI2PipelineGeometry
                else I2GeometryRequest
            )
            or type(self.proposals) is not SampledI2GraphProposals
            or type(self.initial) is not tuple
            or type(self.final) is not tuple
            or len(self.initial) != 4
            or len(self.final) != 4
            or any(type(s) is not GeneratorSnapshot for s in (*self.initial, *self.final))
        ):
            raise ValueError("invalid I2 geometry envelope")
        self.request.__post_init__()
        count, storage = function_record_cost(self, self.limits)
        if count > self.limits.parameters or 4 * storage > self.limits.working_bytes:
            raise ValueError("I2 geometry aggregate limits exceeded")
        self.proposals.validate_replay()
        if not exact_frozen_equal(
            (self.proposals.request, self.proposals.initial),
            (self.request.proposals, self.initial[:2]),
        ):
            raise ValueError("I2 proposal scope differs from geometry identity")
        if not self.accepted:
            if (
                self.layout is not None
                or self.widths is not None
                or self.graph is not None
                or (isinstance(self, SampledI2PipelineGeometry) and self.pipelines != ())
                or (
                    isinstance(self, SampledI2PipelineGeometry)
                    != isinstance(self.request, I2PipelineGeometryRequest | I2ParentGeometryRequest)
                )
                or not exact_frozen_equal(self.final, (*self.proposals.final, *self.initial[2:]))
            ):
                raise ValueError("exhausted I2 geometry retains mechanism work")
            return
        layout, widths, request, plan, registry, named_final, pipeline_plans = (
            plan_i2_geometry_tail(self.request, self.proposals, self.initial)
        )
        if not exact_frozen_equal(
            (self.layout, self.widths, self.final[0]), (layout, widths, named_final)
        ):
            raise ValueError("I2 geometry named tail differs from retained continuation")
        if type(self.graph) is not (
            MaterializedParentGraph
            if isinstance(self, SampledI2ParentGeometry)
            else MaterializedJointGraph
        ):
            raise ValueError("accepted I2 geometry requires frozen plain graph")
        tail_initial = (*self.proposals.final, *self.initial[2:])
        from r0.modules.priors.lib.i2_pipeline_frozen import restore_pipeline_graph

        if not isinstance(self, SampledI2ParentGeometry) and bool(pipeline_plans) != isinstance(
            self, SampledI2PipelineGeometry
        ):
            raise ValueError("I2 pipeline envelope/request mismatch")
        if isinstance(self, SampledI2ParentGeometry) and not pipeline_plans:
            if self.pipelines:
                raise ValueError("I2 parent without pipeline prior retains pipelines")
            from r0.modules.priors.lib.i2_parent_decoding import materialized_parent_from_dict

            assert isinstance(self.request.geometry, GeometryParentRequest)
            materialized_parent_from_dict(
                frozen_payload(self.graph),
                expected_request=request,
                expected_plan=plan,
                expected_registry=registry,
                initial=tail_initial,
                final=self.final,
                composition=self.request.geometry.composition,
            )
        elif isinstance(self, SampledI2PipelineGeometry):
            restored, pipelines = restore_pipeline_graph(
                frozen_payload(self.graph),
                tuple(frozen_payload(p) for p in self.pipelines),
                pipeline_plans=pipeline_plans,
                expected_request=request,
                expected_plan=plan,
                expected_registry=registry,
                initial=tail_initial,
                final=self.final,
                composition=self.request.geometry.composition
                if isinstance(self.request.geometry, GeometryParentRequest)
                else None,
            )
            if not exact_frozen_equal((restored, pipelines), (self.graph, self.pipelines)):
                raise ValueError("I2 pipeline custody differs")
        else:
            materialized_joint_graph_from_dict(
                frozen_payload(self.graph),
                expected_request=request,
                expected_plan=plan,
                expected_registry=registry,
                initial=tail_initial,
                final=self.final,
            )
        report = self.graph.runtime.admit()
        if (
            count + report["parameters"] > self.limits.parameters
            or 4 * (storage + report["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("I2 geometry runtime aggregate limits exceeded")


@dataclass(frozen=True, slots=True)
class SampledI2PipelineGeometry(SampledI2Geometry):
    pipelines: tuple[JointPipelineRealization, ...] = ()
    version: str = "sampled-i2-pipeline-geometry-v2"


@dataclass(frozen=True, slots=True)
class SampledI2ParentGeometry(SampledI2PipelineGeometry):
    version: str = "sampled-i2-parent-geometry-v3"


def sample_i2_geometry(
    request: I2GeometryRequest,
    *,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> SampledI2Geometry:
    if type(request) not in (I2GeometryRequest, I2PipelineGeometryRequest, I2ParentGeometryRequest):
        raise ValueError("I2 geometry requires its frozen request")
    request.__post_init__()
    callers = {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}
    with raw_transactions(callers, None) as (streams, _):
        initial = tuple(
            snapshot_generator(r, byte_limit=request.proposals.raw_limits.state_bytes)
            for r in streams.values()
        )
        proposals = sample_i2_graph_proposals(
            request.proposals, named_rng=streams["named"], raw_rng=streams["raw"]
        )
        layout = widths = graph = None
        pipelines = ()
        if proposals.accepted:
            selected = proposals.selected
            assert selected is not None
            geometry = accepted_geometry_request(request, proposals, initial)
            context = proposals.continuation_context(streams["named"])
            layout, widths, graph, pipelines = materialize_geometry_tail(
                geometry, selected.topology, selected.observations, context, streams, initial
            )
            if type(graph) is not (
                MaterializedParentGraph
                if isinstance(request, I2ParentGeometryRequest)
                else MaterializedJointGraph
            ) or (pipelines and request.version == "i2-proposed-geometry-request-v1"):
                raise ValueError("I2 plain geometry produced unsupported extension")
        final = tuple(
            snapshot_generator(r, byte_limit=request.proposals.raw_limits.state_bytes)
            for r in streams.values()
        )
        result = (
            SampledI2ParentGeometry(
                request, proposals, layout, widths, graph, initial, final, pipelines=pipelines
            )
            if isinstance(request, I2ParentGeometryRequest)
            else SampledI2PipelineGeometry(
                request, proposals, layout, widths, graph, initial, final, pipelines=pipelines
            )
            if request.version == "i2-pipeline-geometry-request-v2"
            else SampledI2Geometry(request, proposals, layout, widths, graph, initial, final)
        )
        result.validate_custody()
        return result
