"""Sample observation geometry and mechanisms without resetting named preferences."""

import numpy as np

from r0.modules.priors.lib.bounded_activations import construction_policy
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.geometry_graph_request import GeometryGraphRequest
from r0.modules.priors.lib.geometry_parent_request import GeometryParentRequest
from r0.modules.priors.lib.geometry_pipeline_request import GeometryPipelineRequest
from r0.modules.priors.lib.geometry_topology import GeometryTopology, sample_geometry_topology
from r0.modules.priors.lib.joint_graph_materialization import materialize_joint_graph
from r0.modules.priors.lib.joint_graph_plans import sample_joint_graph_plan
from r0.modules.priors.lib.joint_observation_plans import sample_joint_observations
from r0.modules.priors.lib.joint_observation_realization import (
    JointObservationRealization,
    materialize_joint_observations,
)
from r0.modules.priors.lib.joint_pipeline_plans import sample_joint_pipeline
from r0.modules.priors.lib.joint_pipeline_realization import JointPipelineRealization
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.joint_width_plans import sample_joint_widths
from r0.modules.priors.lib.observation_channel_layout import allocate_observation_channels
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.record_cost_scope import scoped_record_costs
from r0.modules.priors.lib.sampled_geometry_graph import SampledGeometryGraph
from r0.modules.priors.lib.sampled_parent_geometry import SampledParentGeometry
from r0.modules.priors.lib.sampled_pipeline_geometry import SampledPipelineGeometry


@scoped_record_costs
def sample_geometry_graph(
    request: GeometryGraphRequest,
    *,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> SampledGeometryGraph:
    if type(request) not in (GeometryGraphRequest, GeometryPipelineRequest, GeometryParentRequest):
        raise ValueError("geometry sampling requires its frozen request")
    request.mechanism_raw_limits()
    callers = {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}
    with raw_transactions(callers, None) as (staged, _):
        initial = tuple(
            snapshot_generator(rng, byte_limit=request.raw_limits.state_bytes)
            for rng in staged.values()
        )
        context = JointSamplingContext(
            staged["named"],
            mode=request.mode,
            categorical_policy=request.categorical_policy,
            global_policy=request.global_policy,
        )
        topology = sample_geometry_topology(
            request.topology,
            rng=staged["raw"],
            limits=request.limits,
            raw_limits=request.raw_limits,
        )
        observation_plan = sample_joint_observations(
            context,
            "observations",
            nodes=request.topology.nodes,
            groups=request.groups,
            subsample=request.subsample,
            limits=request.limits,
        )
        observations = materialize_joint_observations(
            observation_plan,
            context.freeze(),
            rng=staged["raw"],
            raw_limits=request.raw_limits,
        )
        layout, widths, graph, pipeline_records = materialize_geometry_tail(
            request, topology, observations, context, staged, initial
        )
        final = tuple(
            snapshot_generator(rng, byte_limit=request.raw_limits.state_bytes)
            for rng in staged.values()
        )
        result = (
            SampledParentGeometry(
                request,
                topology,
                observations,
                layout,
                widths,
                graph,
                initial,
                final,
                pipelines=tuple(pipeline_records),
            )
            if type(request) is GeometryParentRequest
            else SampledPipelineGeometry(
                request,
                topology,
                observations,
                layout,
                widths,
                graph,
                initial,
                final,
                pipelines=tuple(pipeline_records),
            )
            if type(request) is GeometryPipelineRequest
            else SampledGeometryGraph(
                request, topology, observations, layout, widths, graph, initial, final
            )
        )
        result.validate_structure()
        return result


def materialize_geometry_tail(
    request: GeometryGraphRequest,
    topology: GeometryTopology,
    observations: JointObservationRealization,
    context: JointSamplingContext,
    staged: dict[str, np.random.Generator],
    initial: tuple[GeneratorSnapshot, ...],
):
    """Continue accepted geometry in the caller's existing named/raw transaction."""
    layout = allocate_observation_channels(
        observations,
        context.freeze(),
        converter_widths=tuple((1,) * g.count for g in request.groups),
    )
    widths = sample_joint_widths(
        context,
        "widths",
        converter_channels=layout.converter_channels,
        prior=request.width_prior,
        limits=request.limits,
    )
    child_limits = request.mechanism_limits((topology, observations, layout, widths, initial))
    graph_request = request.graph_request(topology.parents, layout, widths, limits=child_limits)
    with construction_policy(request.version):
        plan = sample_joint_graph_plan(
            context,
            "graph",
            parents=graph_request.parents,
            widths=widths.widths,
            calibration_rows=request.calibration_rows,
            root_prior=request.root_prior,
            function_prior=request.function_prior,
            limits=child_limits,
            composition=request.composition if isinstance(request, GeometryParentRequest) else None,
        )
    pipeline_plans = ()
    pipeline_records: list[JointPipelineRealization] = []
    pipeline_prior = (
        request.pipeline_prior
        if isinstance(request, GeometryPipelineRequest | GeometryParentRequest)
        else None
    )
    if pipeline_prior is not None:
        converter_groups = [[""] * count for count in layout.converter_channels]
        for group, spans in zip(request.groups, layout.spans, strict=True):
            for node, start, stop in spans:
                converter_groups[node][start:stop] = [group.name] * (stop - start)
        pipeline_plans = tuple(
            sample_joint_pipeline(
                context,
                f"pipeline:{i}",
                width=width,
                groups=tuple(converter_groups[i]),
                prior=pipeline_prior,
            )
            for i, width in enumerate(widths.widths)
        )
    registry = context.freeze_registry()
    graph = materialize_joint_graph(
        graph_request,
        plan,
        registry,
        staged,
        initial,
        pipeline_plans=pipeline_plans,
        pipeline_records=pipeline_records,
        composition=request.composition if isinstance(request, GeometryParentRequest) else None,
    )
    return layout, widths, graph, tuple(pipeline_records)
