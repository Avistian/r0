"""Strict proposal-to-mechanism archives and frozen episode emission."""

import json
from dataclasses import replace
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.geometry_graph_decoding import decode_geometry_graph_request
from r0.modules.priors.lib.geometry_parent_request import GeometryParentRequest
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_frozen_payload import frozen_payload
from r0.modules.priors.lib.i2_geometry import (
    I2GeometryRequest,
    I2ParentGeometryRequest,
    I2PipelineGeometryRequest,
    SampledI2Geometry,
    SampledI2ParentGeometry,
    SampledI2PipelineGeometry,
    plan_i2_geometry_tail,
)
from r0.modules.priors.lib.i2_graph_proposal_decoding import (
    i2_graph_proposal_request_from_dict,
    i2_graph_proposals_from_dict,
)
from r0.modules.priors.lib.i2_materialized_decoding import materialized_joint_graph_from_dict
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.training_task import TrainingTask

_DEFAULT = CausalLimits()


def i2_geometry_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> I2GeometryRequest:
    admit_function_metadata(data, limits)
    cls = (
        I2ParentGeometryRequest
        if data.get("version") == "i2-parent-geometry-request-v3"
        else I2PipelineGeometryRequest
        if data.get("version") == "i2-pipeline-geometry-request-v2"
        else I2GeometryRequest
    )
    values = gp_fields(data, cls)
    return cls(
        i2_graph_proposal_request_from_dict(values["proposals"], limits=limits),
        decode_geometry_graph_request(values["geometry"], limits),
        values["version"],
    )


def i2_geometry_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> SampledI2Geometry:
    admit_function_metadata(data, limits)
    try:
        parent = data.get("version") == "sampled-i2-parent-geometry-v3"
        extended = parent or data.get("version") == "sampled-i2-pipeline-geometry-v2"
        values = gp_fields(
            data,
            SampledI2ParentGeometry
            if parent
            else SampledI2PipelineGeometry
            if extended
            else SampledI2Geometry,
        )
        if values["version"] not in (
            "sampled-i2-proposed-geometry-v1",
            "sampled-i2-pipeline-geometry-v2",
            "sampled-i2-parent-geometry-v3",
        ):
            raise ValueError("unknown I2 geometry version")
        request = i2_geometry_request_from_dict(values["request"], limits=limits)
        proposals = i2_graph_proposals_from_dict(values["proposals"], limits=request.limits)
        snapshots: list[tuple[GeneratorSnapshot, ...]] = []
        for name in ("initial", "final"):
            states = values[name]
            if type(states) not in (list, tuple) or len(states) != 4:
                raise ValueError("I2 geometry requires four stream snapshots")
            snapshots.append(
                tuple(GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in states)
            )
        initial, final = snapshots
        layout = widths = graph = None
        pipelines = ()
        if proposals.accepted:
            layout, widths, graph_request, plan, registry, _, pipeline_plans = (
                plan_i2_geometry_tail(request, proposals, initial)
            )
            if parent and not pipeline_plans:
                from r0.modules.priors.lib.i2_parent_decoding import materialized_parent_from_dict

                assert isinstance(request.geometry, GeometryParentRequest)
                graph = materialized_parent_from_dict(
                    values["graph"],
                    expected_request=graph_request,
                    expected_plan=plan,
                    expected_registry=registry,
                    initial=(*proposals.final, *initial[2:]),
                    final=final,
                    composition=request.geometry.composition,
                )
            elif extended:
                from r0.modules.priors.lib.i2_pipeline_frozen import restore_pipeline_graph

                graph, pipelines = restore_pipeline_graph(
                    values["graph"],
                    values["pipelines"],
                    pipeline_plans=pipeline_plans,
                    expected_request=graph_request,
                    expected_plan=plan,
                    expected_registry=registry,
                    initial=(*proposals.final, *initial[2:]),
                    final=final,
                    composition=request.geometry.composition
                    if isinstance(request.geometry, GeometryParentRequest)
                    else None,
                )
            else:
                graph = materialized_joint_graph_from_dict(
                    values["graph"],
                    expected_request=graph_request,
                    expected_plan=plan,
                    expected_registry=registry,
                    initial=(*proposals.final, *initial[2:]),
                    final=final,
                )
        result = (
            SampledI2ParentGeometry(
                request,
                proposals,
                layout,
                widths,
                graph,
                initial,
                final,
                values["version"],
                pipelines=pipelines,
            )
            if parent
            else SampledI2PipelineGeometry(
                request,
                proposals,
                layout,
                widths,
                graph,
                initial,
                final,
                values["version"],
                pipelines=pipelines,
            )
            if extended
            else SampledI2Geometry(
                request, proposals, layout, widths, graph, initial, final, values["version"]
            )
        )
        if not construction_matches(result, data):
            raise ValueError("I2 geometry archive differs from retained reconstruction")
        result.validate_custody()
        return result
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed I2 geometry archive") from error


def generate_i2_geometry(
    recipe: SampledI2Geometry, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    recipe.validate_custody()
    if recipe.exhausted:
        from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError

        raise I2ProposalExhaustedError(recipe, seed=seed, task_id=task_id)
    task = generate_functional_causal(recipe.runtime, seed=seed, task_id=task_id, device=device)
    config = frozen_payload(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    card = {
        "version": recipe.version,
        "family": "i2_proposed_geometry",
        "proposal_count": len(recipe.proposals.proposals),
        "filter_unpredictable_graphs": recipe.request.proposals.filter_unpredictable_graphs,
        "qualification": (
            "Pinned I2 proposal law with r0 named/raw stream separation and finite proposal cap; "
            "authored r0 geometry mechanisms/calibration; inclusive ancestor overlap "
            "does not establish predictive usefulness or complete GraphSCM reproduction"
        ),
        "geometry": json.loads(task.mechanism_json),
    }
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.split, recipe.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
