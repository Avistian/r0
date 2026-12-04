"""Verify actual-batch equations and retained fits without fitting functions again."""

from dataclasses import replace
from typing import Any

import torch

from r0.modules.priors.lib.batch_graph_pass import (
    BatchGraphNode,
    BatchGraphPass,
    MaterializedBatchGraphPass,
)
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_parent_frozen import (
    frozen_parent_from_dict,
    parent_calibration_values,
)
from r0.modules.priors.lib.i2_raw_bindings import FrozenRawBindings, FrozenRawSource
from r0.modules.priors.lib.joint_function_realization_decoding import (
    joint_function_realization_from_dict,
)
from r0.modules.priors.lib.joint_graph_admission import admit_joint_graph
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan
from r0.modules.priors.lib.joint_graph_request import JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePlan, JointPipelinePrior
from r0.modules.priors.lib.joint_pipeline_realization import fit_pipeline_population
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.joint_root_plans import JointRootPlan
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
)
from r0.modules.priors.lib.joint_root_realization_decoding import joint_root_realization_from_dict
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.parent_composition_plans import (
    ParentCompositionPrior,
    ParentFunctionPlan,
)
from r0.modules.priors.lib.parent_function_realization import ParentFunctionRealization
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


def frozen_batch_from_dict(
    data: dict[str, Any],
    *,
    request: JointGraphRequest,
    plan: JointGraphPlan,
    pipelines: tuple[JointPipelinePlan, ...],
    registry: JointOperationRegistry,
    prior: JointPipelinePrior,
    composition: ParentCompositionPrior | None,
    initial: tuple[GeneratorSnapshot, ...],
    named_final: GeneratorSnapshot,
) -> BatchGraphPass:
    admit_function_metadata(data, request.limits)
    values = gp_fields(data, MaterializedBatchGraphPass)
    for key, expected in (
        ("request", request),
        ("plan", plan),
        ("registry", registry),
        ("pipeline_prior", prior),
        ("composition", composition),
        ("initial", initial),
    ):
        if not construction_matches(expected, values[key]):
            raise ValueError("I2 actual-batch named controls differ")
    if (
        type(values["nodes"]) not in (tuple, list)
        or len(values["nodes"]) != len(plan.nodes)
        or len(pipelines) != len(plan.nodes)
    ):
        raise ValueError("I2 batch node count differs")
    if type(values["raw"]) not in (tuple, list) or len(values["raw"]) > request.raw_limits.draws:
        raise ValueError("I2 batch raw count exceeds limits")
    raw = tuple(decode_fitted_raw_draw(gp_fields(d, RawDrawRecord)) for d in values["raw"])
    realizations: list[
        JointRootRealization | RootFunctionRealization | ParentFunctionRealization
    ] = []
    for node, record in zip(plan.nodes, values["nodes"], strict=True):
        mechanism = record["mechanism"]
        if isinstance(node.mechanism, JointRootPlan):
            realizations.append(
                joint_root_realization_from_dict(
                    mechanism, decisions=registry.decisions, limits=request.limits
                )
            )
        elif isinstance(node.mechanism, ParentFunctionPlan):
            realizations.append(
                frozen_parent_from_dict(
                    mechanism,
                    plan=node.mechanism,
                    decisions=registry.decisions,
                    limits=request.limits,
                )
            )
        else:
            realizations.append(
                joint_function_realization_from_dict(
                    mechanism, decisions=registry.decisions, limits=request.limits
                )
            )
    if any(
        not exact_frozen_equal(r.plan, n.mechanism)
        for r, n in zip(realizations, plan.nodes, strict=True)
    ):
        raise ValueError("I2 batch mechanism differs from named plan")
    admission = admit_joint_graph(request, plan, registry)
    bindings = FrozenRawBindings(
        FrozenRawSource(request, registry, admission, tuple(realizations), raw)
    )
    streams = {
        role: s.restore(byte_limit=request.raw_limits.state_bytes)
        for role, s in zip(("named", "raw", "calibration", "fit"), initial, strict=True)
    }
    nodes: list[BatchGraphNode] = []
    states: list[torch.Tensor] = []
    cursor = 0
    for i, (node, realized, pipeline, record) in enumerate(
        zip(plan.nodes, realizations, pipelines, values["nodes"], strict=True)
    ):
        start, stop = record.get("raw_start"), record.get("raw_stop")
        if (
            type(start) is not int
            or type(stop) is not int
            or not start == cursor <= stop <= len(raw)
        ):
            raise ValueError("I2 batch node interval differs")
        if isinstance(realized, JointRootRealization):
            value = torch.tensor(realized.outputs, dtype=torch.float64)
        else:
            incoming = torch.cat([states[parent] for parent in node.parents], dim=1)
            if isinstance(realized, ParentFunctionRealization):
                members = [
                    ("joint-fit", realized.joint),
                    *((f"parent:{k}-fit", c) for k, c in enumerate(realized.children)),
                    ("reducer-fit", realized.reducer),
                ]
                for role, member in members:
                    if getattr(member, "calibration", None) is not None:
                        expected, sample = parent_calibration_values(realized, role, incoming)
                        if not torch.equal(
                            expected, torch.tensor(sample.sample, dtype=torch.float64)
                        ):
                            raise ValueError("I2 batch parent fit inputs differ")
            else:
                sample = getattr(realized, "calibration", None)
                if sample is not None and not torch.equal(
                    incoming, torch.tensor(sample.sample, dtype=torch.float64)
                ):
                    raise ValueError("I2 batch function fit inputs differ")
            value = evaluate_admitted_function(realized.function, incoming)
        boundary = next(
            (
                j
                for j in range(start, stop)
                if raw[j].owner[: len(pipeline.operation)] == pipeline.operation
            ),
            stop,
        )
        for j in range(start, boundary):
            bindings.validate_primitive(j, streams["raw"])
            raw[j].replay(streams[raw[j].stream])
        ledger = RawDrawLedger(limits=admission.raw_limits)
        with ledger.transactions({key: streams[key] for key in ("raw", "calibration", "fit")}) as (
            staged,
            capture,
        ):
            fitted = fit_pipeline_population(
                pipeline,
                registry.decisions,
                value,
                identity=f"batch-node-{i}-pipeline-fit",
                streams=staged,
                capture=capture,
                limits=request.limits,
                raw_start=0,
            )
            evaluation = PipelineEvaluation(fitted.pipeline, i, None)
            value = evaluation.before_noise(value)
            if prior.gaussian_noise:
                noise = recorded_draw(
                    staged["raw"],
                    capture,
                    owner=pipeline.operation,
                    role="batch-structural-noise",
                    distribution="normal",
                    shape=(request.task.rows, node.width),
                )
                value = value + pipeline.sigma * torch.tensor(noise, dtype=torch.float64)
            state, readout = evaluation.finish(value)
        produced = tuple(replace(d, sequence=boundary + j) for j, d in enumerate(ledger.freeze()))
        if not exact_frozen_equal(produced, raw[boundary:stop]):
            raise ValueError("I2 batch pipeline raw transcript differs")
        bindings.covered.update(range(boundary, stop))
        result = BatchGraphNode(
            realized,
            pipeline,
            fitted.calibration,
            fitted.weights,
            fitted.pipeline,
            frozen_matrix(state.numpy()),
            frozen_matrix(readout.numpy()),
            start,
            stop,
        )
        if not construction_matches(result, record):
            raise ValueError("I2 batch retained node equation differs")
        nodes.append(result)
        states.append(state)
        cursor = stop
    if cursor != len(raw) or bindings.covered != set(range(len(raw))):
        raise ValueError("I2 batch raw draw ownership incomplete")
    final = (
        named_final,
        *(
            snapshot_generator(streams[role], byte_limit=request.raw_limits.state_bytes)
            for role in ("raw", "calibration", "fit")
        ),
    )
    result = MaterializedBatchGraphPass(
        request,
        prior,
        composition,
        plan,
        registry,
        tuple(nodes),
        tuple(range(request.task.rows)),
        raw,
        initial,
        final,
    )
    if not construction_matches(result, data):
        raise ValueError("I2 batch archive differs from frozen reconstruction")
    return result
