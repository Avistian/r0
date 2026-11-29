"""One complete source-style numerical DAG pass, fitted on its actual row population."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.generation_errors import NumericalGenerationError
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_function_calibration import FunctionCalibrationSample
from r0.modules.priors.lib.joint_function_realization import materialize_joint_function
from r0.modules.priors.lib.joint_graph_admission import admit_joint_graph
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan, sample_joint_graph_plan
from r0.modules.priors.lib.joint_graph_request import JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import (
    JointPipelinePlan,
    JointPipelinePrior,
    sample_joint_pipeline,
)
from r0.modules.priors.lib.joint_pipeline_realization import fit_pipeline_population
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.joint_root_plans import JointRootPlan
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
    materialize_joint_root,
)
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline, PipelineEvaluation
from r0.modules.priors.lib.parent_composition_plans import (
    ParentCompositionPrior,
    ParentFunctionPlan,
)
from r0.modules.priors.lib.parent_function_realization import (
    ParentFunctionRealization,
    materialize_parent_function,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.weight_geometry import Matrix
from r0.modules.priors.lib.weight_vectors import WeightVector

_PIPELINE = JointPipelinePrior()


@dataclass(frozen=True, slots=True)
class BatchGraphNode:
    mechanism: JointRootRealization | RootFunctionRealization | ParentFunctionRealization
    plan: JointPipelinePlan
    calibration: FunctionCalibrationSample
    weights: WeightVector | None
    pipeline: CausalNodePipeline
    state: Matrix
    readout: Matrix
    raw_start: int
    raw_stop: int
    version: str = "actual-batch-graph-node-v1"


@dataclass(frozen=True, slots=True)
class BatchGraphPass:
    request: JointGraphRequest
    pipeline_prior: JointPipelinePrior
    composition: ParentCompositionPrior | None
    plan: JointGraphPlan
    registry: JointOperationRegistry
    nodes: tuple[BatchGraphNode, ...]
    row_ids: tuple[int, ...]
    raw: tuple[RawDrawRecord, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    version: str = "actual-batch-graph-pass-v1"

    @property
    def inputs(self) -> Matrix:
        return tuple(
            tuple(self.nodes[i].readout[row][j] for i, j in self.request.observed)
            for row in self.row_ids
        )

    @property
    def scores(self) -> Matrix:
        return tuple(
            tuple(self.nodes[i].readout[row][j] for i, j in self.request.target)
            for row in self.row_ids
        )

    def validate_replay(self) -> None:
        from dataclasses import asdict

        from r0.modules.priors.lib.batch_graph_pass_decoding import batch_graph_pass_from_dict

        batch_graph_pass_from_dict(asdict(self), limits=self.request.limits)


def batch_groups(request: JointGraphRequest) -> tuple[tuple[str, ...], ...]:
    """The source reserves leading converter channels; never silently remap readouts."""
    if type(request) is not JointGraphRequest:
        raise ValueError("batch graph requires its frozen graph request")
    if request.calibration_rows != request.task.rows:
        raise ValueError("batch graph calibration rows must equal actual emitted rows")
    if request.noise or request.authored_pipelines:
        raise ValueError("batch graph uses its sampled pipeline noise and transformations")
    if request.task.rows > 20_000:
        raise ValueError("batch graph exceeds the bounded row count")
    groups: list[tuple[str, ...]] = []
    for i in range(len(request.widths)):
        refs = sorted(
            [(channel, "x") for node, channel in request.observed if node == i]
            + [(channel, "y") for node, channel in request.target if node == i]
        )
        if tuple(channel for channel, _ in refs) != tuple(range(len(refs))):
            raise ValueError("batch graph readouts require distinct leading reserved channels")
        groups.append(tuple(group for _, group in refs))
    return tuple(groups)


def sample_batch_graph_pass(
    request: JointGraphRequest,
    *,
    pipeline_prior: JointPipelinePrior = _PIPELINE,
    composition: ParentCompositionPrior | None = None,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> BatchGraphPass:
    """Fit and execute one actual batch; caller streams publish only after all nodes.

    The calibration stream supplies root rows, which are also the emitted rows.
    Descendants fit on final parent states from this same pass. No independent
    ancestor prefix is generated, and no failed draw triggers a replacement graph.
    """
    groups = batch_groups(request)
    if type(pipeline_prior) is not JointPipelinePrior:
        raise ValueError("batch graph requires the source numerical pipeline prior")
    if composition is not None and type(composition) is not ParentCompositionPrior:
        raise ValueError("batch graph requires a frozen parent composition prior")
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
        plan = sample_joint_graph_plan(
            context,
            "graph",
            parents=request.parents,
            widths=request.widths,
            calibration_rows=request.task.rows,
            root_prior=request.root_prior,
            function_prior=request.function_prior,
            limits=request.limits,
            composition=composition,
        )
        pipelines = tuple(
            sample_joint_pipeline(
                context, f"pipeline-{i}", width=width, groups=groups[i], prior=pipeline_prior
            )
            for i, width in enumerate(request.widths)
        )
        registry = context.freeze_registry()
        plan.validate(registry)
        admission = admit_joint_graph(request, plan, registry)
        meta, storage = function_record_cost(pipelines, request.limits)
        # Pipeline samples/outputs and repeated replay copies are additional to
        # function-fit bounds; reserve these before any raw arrays are drawn.
        extra = 32 * request.task.rows * sum(request.widths) + 8 * meta
        remaining = request.limits.parameters - admission.planned_parameters - extra
        bytes_left = (
            request.limits.working_bytes
            - admission.planned_working_bytes
            - 128 * extra
            - 8 * storage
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
                    raise NumericalGenerationError(
                        "nonfinite batch graph state or captured readout"
                    )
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
        result = BatchGraphPass(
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
