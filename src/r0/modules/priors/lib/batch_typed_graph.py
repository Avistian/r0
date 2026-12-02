"""Typed graph first passes fitted and emitted on one actual ancestral population."""

from dataclasses import asdict, dataclass

import numpy as np

from r0.modules.priors.lib.batch_graph_pass import BatchGraphNode
from r0.modules.priors.lib.categorical_converter_realization import (
    CategoricalConverterRealization,
)
from r0.modules.priors.lib.converted_graph_planning import ConvertedGraphPlan, plan_converted_graph
from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePrior
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.weight_geometry import Matrix


@dataclass(frozen=True, slots=True)
class BatchCategoryCapture:
    variable: int
    node: int
    fitted: CategoricalConverterRealization
    categories: tuple[int, ...]
    scores: Matrix
    probabilities: Matrix
    uniforms: tuple[float, ...]
    version: str = "actual-batch-category-capture-v1"


@dataclass(frozen=True, slots=True)
class TypedBatchGraphPass:
    request: ConvertedGraphRequest
    plan: ConvertedGraphPlan
    registry: JointOperationRegistry
    nodes: tuple[BatchGraphNode, ...]
    categories: tuple[BatchCategoryCapture, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    raw: tuple[RawDrawRecord, ...]
    row_ids: tuple[int, ...]
    version: str = "actual-typed-batch-graph-pass-v1"

    def capture(self, variable: int) -> tuple[float, ...]:
        spans = (*self.plan.layout.spans[0], *self.plan.layout.spans[1])
        if type(variable) is not int or not 0 <= variable < len(spans):
            raise ValueError("typed batch variable is outside its observation layout")
        category = next((c for c in self.categories if c.variable == variable), None)
        if category is not None:
            return tuple(float(v) for v in category.categories)
        node, start, _ = spans[variable]
        return tuple(row[start] for row in self.nodes[node].readout)

    @property
    def inputs(self) -> Matrix:
        columns = tuple(self.capture(i) for i in range(len(self.request.vocabularies)))
        return tuple(tuple(column[row] for column in columns) for row in self.row_ids)

    @property
    def targets(self) -> tuple[float, ...]:
        return self.capture(len(self.request.vocabularies))

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.batch_typed_decoding import typed_batch_graph_pass_from_dict

        typed_batch_graph_pass_from_dict(asdict(self), limits=self.request.limits)


def sample_typed_batch_graph_pass(
    request: ConvertedGraphRequest,
    *,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> TypedBatchGraphPass:
    if type(request) is not ConvertedGraphRequest or request.calibration_rows != request.rows:
        raise ValueError("typed batch requires its request and exact actual row count")
    if type(request.pipeline_prior) is not JointPipelinePrior or request.rows > 20_000:
        raise ValueError("typed batch requires bounded rows and numerical preprocessing prior")
    callers = {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}
    with raw_transactions(callers, None) as (staged, _):
        initial = tuple(
            snapshot_generator(r, byte_limit=request.raw_limits.state_bytes)
            for r in staged.values()
        )
        context = JointSamplingContext(
            staged["named"],
            mode=request.mode,
            categorical_policy=request.categorical_policy,
            global_policy=request.global_policy,
        )
        plan = plan_converted_graph(request, context, staged["raw"])
        registry = context.freeze_registry()
        from r0.modules.priors.lib.typed_batch_materialization import materialize_typed_batch_tail

        return materialize_typed_batch_tail(request, plan, registry, staged, initial)


@dataclass(frozen=True, slots=True)
class MaterializedTypedBatchGraphPass(TypedBatchGraphPass):
    version: str = "materialized-typed-batch-graph-pass-v1"

    def validate_replay(self) -> None:
        raise ValueError("materialized typed batch requires enclosing source custody")
