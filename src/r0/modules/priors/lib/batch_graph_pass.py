"""One complete source-style numerical DAG pass, fitted on its actual row population."""

from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_calibration import FunctionCalibrationSample
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan, sample_joint_graph_plan
from r0.modules.priors.lib.joint_graph_request import JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import (
    JointPipelinePlan,
    JointPipelinePrior,
    sample_joint_pipeline,
)
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
)
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline
from r0.modules.priors.lib.parent_composition_plans import (
    ParentCompositionPrior,
)
from r0.modules.priors.lib.parent_function_realization import (
    ParentFunctionRealization,
)
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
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


@dataclass(frozen=True, slots=True)
class MaterializedBatchGraphPass(BatchGraphPass):
    """An actual population whose full named scope belongs to an outer envelope."""

    version: str = "materialized-batch-graph-pass-v1"

    def validate_replay(self) -> None:
        raise ValueError("materialized batch requires its enclosing source custody")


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
        from r0.modules.priors.lib.batch_graph_materialization import materialize_planned_batch

        return materialize_planned_batch(
            request,
            pipeline_prior=pipeline_prior,
            composition=composition,
            plan=plan,
            pipelines=pipelines,
            registry=registry,
            staged=staged,
            initial=initial,
        )
