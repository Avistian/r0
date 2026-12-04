"""Reconstruct pipeline calibration algebra from frozen mechanisms, never fit them."""

from dataclasses import replace
from typing import Any, cast

from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_materialized_decoding import materialized_joint_graph_from_dict
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan
from r0.modules.priors.lib.joint_graph_request import JointGraphNoise, JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePlan
from r0.modules.priors.lib.joint_pipeline_realization import (
    JointPipelineRealization,
    fit_node_pipeline,
    pipeline_noise,
)
from r0.modules.priors.lib.parent_composition_plans import ParentCompositionPrior
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


def restore_pipeline_graph(
    data: dict[str, Any],
    records: Any,
    *,
    pipeline_plans: tuple[JointPipelinePlan, ...],
    expected_request: JointGraphRequest,
    expected_plan: JointGraphPlan,
    expected_registry: JointOperationRegistry,
    initial: tuple[GeneratorSnapshot, ...],
    final: tuple[GeneratorSnapshot, ...],
    composition: ParentCompositionPrior | None = None,
):
    """Only standardization/warp equations are recomputed; frozen functions stay fixed."""
    admit_function_metadata((data, records), expected_request.limits)
    if type(records) not in (tuple, list) or len(records) != len(pipeline_plans):
        raise ValueError("I2 pipeline records differ from planned node count")
    if len(pipeline_plans) != len(expected_plan.nodes):
        raise ValueError("I2 pipeline plans require one per node")
    runtime = functional_recipe_from_dict(data["runtime"], limits=expected_request.limits)
    raw = tuple(decode_fitted_raw_draw(gp_fields(d, RawDrawRecord)) for d in data["raw"])
    if len(raw) > expected_request.raw_limits.draws:
        raise ValueError("I2 pipeline raw ledger exceeds limits")
    streams = {
        role: state.restore(byte_limit=expected_request.raw_limits.state_bytes)
        for role, state in zip(("named", "raw", "calibration", "fit"), initial, strict=True)
    }
    ledger = RawDrawLedger(limits=expected_request.raw_limits)
    pipelines: list[JointPipelineRealization] = []
    cursor = 0
    for i, (plan, record) in enumerate(zip(pipeline_plans, cast(list[Any], records), strict=True)):
        if type(record) is not dict:
            raise ValueError("I2 pipeline requires exact retained record")
        record = cast(dict[str, Any], record)
        start, stop = record.get("raw_start"), record.get("raw_stop")
        if (
            type(start) is not int
            or type(stop) is not int
            or not cursor <= start < stop <= len(raw)
        ):
            raise ValueError("I2 pipeline raw interval is invalid")
        for draw in raw[cursor:start]:
            draw.replay(streams[draw.stream])
        # Prefix equations evaluate the frozen functions and already finalized ancestors.
        # The current node has no pipeline/noise, exactly as during construction.
        noise = expected_request.noise[i] if expected_request.noise else JointGraphNoise()
        bare = replace(
            runtime.nodes[i],
            pipeline=None,
            noise_scale=(),
            exogenous=noise.exogenous,
            noise_response=noise.response,
        )
        with ledger.transactions(
            {name: streams[name] for name in ("raw", "calibration", "fit")}
        ) as (staged, capture):
            before = len(capture.freeze())
            fitted = fit_node_pipeline(
                plan,
                expected_registry.decisions,
                (*runtime.nodes[:i], bare),
                rows=expected_request.calibration_rows,
                streams=staged,
                capture=capture,
                limits=expected_request.limits,
                retained=(expected_request, expected_plan, expected_registry, initial),
            )
        produced = ledger.freeze()[before:]
        if len(produced) != stop - start:
            raise ValueError("I2 pipeline calibration draw count differs")
        from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal

        if not exact_frozen_equal(
            tuple(replace(d, sequence=start + j) for j, d in enumerate(produced)), raw[start:stop]
        ):
            raise ValueError("I2 pipeline calibration transcript differs")
        fitted = replace(fitted, raw_start=start, raw_stop=stop)
        if not construction_matches(fitted, record):
            raise ValueError("I2 pipeline frozen calibration differs")
        pipelines.append(fitted)
        cursor = stop
    request = replace(
        expected_request,
        authored_pipelines=tuple(p.pipeline for p in pipelines),
        noise=tuple(pipeline_noise(p) for p in pipelines),
    )
    if composition is not None:
        from r0.modules.priors.lib.i2_parent_decoding import materialized_parent_from_dict

        graph = materialized_parent_from_dict(
            data,
            expected_request=request,
            expected_plan=expected_plan,
            expected_registry=expected_registry,
            initial=initial,
            final=final,
            composition=composition,
            pipeline_ranges=tuple((p.raw_start, p.raw_stop) for p in pipelines),
        )
    else:
        graph = materialized_joint_graph_from_dict(
            data,
            expected_request=request,
            expected_plan=expected_plan,
            expected_registry=expected_registry,
            initial=initial,
            final=final,
            pipeline_ranges=tuple((p.raw_start, p.raw_stop) for p in pipelines),
        )
    return graph, tuple(pipelines)
