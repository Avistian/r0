"""One complete source-style numerical DAG pass, fitted on its actual row population."""

from dataclasses import replace

import numpy as np
import torch

from r0.modules.priors.lib.batch_graph_pass import (
    BatchGraphNode,
    BatchGraphPass,
    MaterializedBatchGraphPass,
)
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.generation_errors import NumericalGenerationError
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_function_realization import materialize_joint_function
from r0.modules.priors.lib.joint_graph_admission import admit_joint_graph
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan
from r0.modules.priors.lib.joint_graph_request import JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import (
    JointPipelinePlan,
    JointPipelinePrior,
)
from r0.modules.priors.lib.joint_pipeline_realization import fit_pipeline_population
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.joint_root_plans import JointRootPlan
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
    materialize_joint_root,
)
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.parent_composition_plans import (
    ParentCompositionPrior,
    ParentFunctionPlan,
)
from r0.modules.priors.lib.parent_function_realization import (
    ParentFunctionRealization,
    materialize_parent_function,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw


def materialize_planned_batch(
    request: JointGraphRequest,
    *,
    pipeline_prior: JointPipelinePrior,
    composition: ParentCompositionPrior | None,
    plan: JointGraphPlan,
    pipelines: tuple[JointPipelinePlan, ...],
    registry: JointOperationRegistry,
    staged: dict[str, np.random.Generator],
    initial: tuple[GeneratorSnapshot, ...],
    enclosed: bool = False,
) -> BatchGraphPass:
    """Materialize already planned actual rows without resetting the named scope."""
    plan.validate(registry)
    admission = admit_joint_graph(request, plan, registry)
    meta, storage = function_record_cost(pipelines, request.limits)
    # Pipeline samples/outputs and repeated replay copies are additional to
    # function-fit bounds; reserve these before any raw arrays are drawn.
    extra = 32 * request.task.rows * sum(request.widths) + 8 * meta
    remaining = request.limits.parameters - admission.planned_parameters - extra
    bytes_left = (
        request.limits.working_bytes - admission.planned_working_bytes - 128 * extra - 8 * storage
    )
    if remaining <= 0 or bytes_left <= 4 * request.raw_limits.state_bytes:
        raise ValueError("batch graph aggregate pipeline budget exceeded")
    raw_limits = replace(
        admission.raw_limits,
        numbers=min(admission.raw_limits.numbers, remaining // 2),
        working_bytes=min(admission.raw_limits.working_bytes, bytes_left // 2, 32 * remaining),
    )
    ledger = RawDrawLedger(limits=raw_limits)
    nodes: list[BatchGraphNode] = []
    states: list[torch.Tensor] = []
    with ledger.transactions({key: staged[key] for key in ("raw", "calibration", "fit")}) as (
        streams,
        capture,
    ):
        for i, node in enumerate(plan.nodes):
            start = len(capture.freeze())
            mechanism = node.mechanism
            identity = f"batch-node-{i}-function-fit"
            realized: JointRootRealization | RootFunctionRealization | ParentFunctionRealization
            if isinstance(mechanism, JointRootPlan):
                realized = materialize_joint_root(
                    mechanism,
                    registry.decisions,
                    rng=streams["raw"],
                    calibration_rng=streams["calibration"],
                    fit_rng=streams["fit"],
                    calibration_id=identity,
                    limits=request.limits,
                    capture=capture,
                )
                value = torch.tensor(realized.outputs, dtype=torch.float64)
            else:
                incoming = torch.cat([states[parent] for parent in node.parents], dim=1)
                if isinstance(mechanism, ParentFunctionPlan):
                    realized = materialize_parent_function(
                        mechanism,
                        registry.decisions,
                        streams=streams,
                        capture=capture,
                        population=lambda _role, incoming=incoming: incoming.numpy(),
                        limits=request.limits,
                    )
                else:
                    realized = materialize_joint_function(
                        mechanism,
                        registry.decisions,
                        rng=streams["raw"],
                        fit_rng=streams["fit"],
                        calibration=incoming.numpy(),
                        calibration_id=identity,
                        limits=request.limits,
                        capture=capture,
                    )
                value = evaluate_admitted_function(realized.function, incoming)
            fitted = fit_pipeline_population(
                pipelines[i],
                registry.decisions,
                value,
                identity=f"batch-node-{i}-pipeline-fit",
                streams=streams,
                capture=capture,
                limits=request.limits,
                raw_start=len(capture.freeze()),
            )
            evaluation = PipelineEvaluation(fitted.pipeline, i, None)
            value = evaluation.before_noise(value)
            if pipeline_prior.gaussian_noise:
                noise = recorded_draw(
                    streams["raw"],
                    capture,
                    owner=pipelines[i].operation,
                    role="batch-structural-noise",
                    distribution="normal",
                    shape=(request.task.rows, node.width),
                )
                value = value + pipelines[i].sigma * torch.tensor(noise, dtype=torch.float64)
            state, readout = evaluation.finish(value)
            if not torch.isfinite(state).all() or not torch.isfinite(readout).all():
                raise NumericalGenerationError("nonfinite batch graph state or captured readout")
            states.append(state)
            nodes.append(
                BatchGraphNode(
                    realized,
                    pipelines[i],
                    fitted.calibration,
                    fitted.weights,
                    fitted.pipeline,
                    frozen_matrix(state.numpy()),
                    frozen_matrix(readout.numpy()),
                    start,
                    len(capture.freeze()),
                )
            )
        raw = capture.freeze()
    final = tuple(
        snapshot_generator(rng, byte_limit=request.raw_limits.state_bytes)
        for rng in staged.values()
    )
    cls = MaterializedBatchGraphPass if enclosed else BatchGraphPass
    result = cls(
        request,
        pipeline_prior,
        composition,
        plan,
        registry,
        tuple(nodes),
        tuple(range(request.task.rows)),
        raw,
        initial,
        final,
    )
    function_record_cost(result, request.limits)
    return result
