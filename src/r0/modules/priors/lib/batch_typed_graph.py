"""Typed graph first passes fitted and emitted on one actual ancestral population."""

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from r0.modules.priors.lib.batch_graph_pass import BatchGraphNode
from r0.modules.priors.lib.categorical_converter_realization import (
    CategoricalConverterRealization,
    fit_categorical_converter,
)
from r0.modules.priors.lib.converted_graph_admission import admit_converted_construction
from r0.modules.priors.lib.converted_graph_planning import ConvertedGraphPlan, plan_converted_graph
from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.generation_errors import NumericalGenerationError
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_function_realization import materialize_joint_function
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePrior
from r0.modules.priors.lib.joint_pipeline_realization import (
    fit_numerical_converters,
    fit_pipeline_population,
)
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.joint_root_plans import JointRootPlan
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
    materialize_joint_root,
)
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.parent_composition_plans import ParentFunctionPlan
from r0.modules.priors.lib.parent_function_realization import (
    ParentFunctionRealization,
    materialize_parent_function,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions, recorded_draw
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
        plan.mechanisms.validate(registry)
        raw_limits = admit_converted_construction(request, plan, registry)
        # Additional retained full-pass states, categorical scores and replay copies.
        extra = (
            32
            * request.rows
            * (sum(plan.widths.widths) + sum(len(c.vocabulary) for c in plan.categories if c))
        )
        if extra >= raw_limits.numbers or 128 * extra >= raw_limits.working_bytes:
            raise ValueError("typed batch retained population exceeds aggregate budget")
        raw_limits = replace(
            raw_limits,
            numbers=raw_limits.numbers - extra,
            working_bytes=raw_limits.working_bytes - 128 * extra,
        )
        ledger = RawDrawLedger(limits=raw_limits)
        nodes: list[BatchGraphNode] = []
        captures: list[BatchCategoryCapture] = []
        states: list[torch.Tensor] = []
        spans = (*plan.layout.spans[0], *plan.layout.spans[1])
        with ledger.transactions({k: staged[k] for k in ("raw", "calibration", "fit")}) as (
            streams,
            capture,
        ):
            for i, node in enumerate(plan.mechanisms.nodes):
                start = len(capture.freeze())
                mechanism = node.mechanism
                realized: JointRootRealization | RootFunctionRealization | ParentFunctionRealization
                if isinstance(mechanism, JointRootPlan):
                    realized = materialize_joint_root(
                        mechanism,
                        registry.decisions,
                        rng=streams["raw"],
                        calibration_rng=streams["calibration"],
                        fit_rng=streams["fit"],
                        calibration_id=f"typed-batch-{i}-root",
                        limits=request.limits,
                        capture=capture,
                    )
                    value = torch.tensor(realized.outputs, dtype=torch.float64)
                else:
                    incoming = torch.cat([states[p] for p in node.parents], dim=1)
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
                            calibration_id=f"typed-batch-{i}-function",
                            limits=request.limits,
                            capture=capture,
                        )
                    value = evaluate_admitted_function(realized.function, incoming)
                fitted = fit_pipeline_population(
                    plan.pipelines[i],
                    registry.decisions,
                    value,
                    identity=f"typed-batch-{i}-pipeline",
                    streams=streams,
                    capture=capture,
                    limits=request.limits,
                    raw_start=len(capture.freeze()),
                )
                preprocessed = PipelineEvaluation(fitted.pipeline, i, None).before_noise(value)
                numerical = fit_numerical_converters(
                    plan.numerical[i],
                    preprocessed,
                    identity=f"typed-batch-{i}-numerical",
                    streams=streams,
                    capture=capture,
                    limits=request.limits,
                )
                pipeline = replace(fitted.pipeline, converters=numerical)
                evaluation = PipelineEvaluation(pipeline, i, None)
                state = evaluation.before_noise(value)
                for j, (category, (receiver, first, stop)) in enumerate(
                    zip(plan.categories, spans, strict=True)
                ):
                    if category is None or receiver != i:
                        continue
                    fitted_category = fit_categorical_converter(
                        category,
                        registry.decisions,
                        name=f"variable-{j}",
                        start=first,
                        values=preprocessed[:, first:stop].numpy(),
                        identity=f"typed-batch-{i}-category-{j}",
                        streams=streams,
                        capture=capture,
                        limits=request.limits,
                        population="actual-batch",
                    )
                    converter = fitted_category.converter
                    uniforms = None
                    if converter.uses_uniforms:
                        uniforms = torch.tensor(
                            recorded_draw(
                                streams["raw"],
                                capture,
                                owner=category.operation,
                                role="batch-category-uniform",
                                distribution="random",
                                shape=(request.rows,),
                            ),
                            dtype=torch.float64,
                        )
                    emission = converter.apply(state[:, first:stop], uniforms=uniforms)
                    state[:, first:stop] = emission.state
                    captures.append(
                        BatchCategoryCapture(
                            j,
                            i,
                            fitted_category,
                            tuple(int(v) for v in emission.categories),
                            frozen_matrix(emission.scores.numpy()),
                            frozen_matrix(emission.probabilities.numpy()),
                            () if uniforms is None else tuple(float(v) for v in uniforms),
                        )
                    )
                if request.pipeline_prior.gaussian_noise:
                    noise = recorded_draw(
                        streams["raw"],
                        capture,
                        owner=plan.pipelines[i].operation,
                        role="typed-batch-structural-noise",
                        distribution="normal",
                        shape=(request.rows, node.width),
                    )
                    state = state + plan.pipelines[i].sigma * torch.tensor(
                        noise, dtype=torch.float64
                    )
                state, readout = evaluation.finish(state)
                if not torch.isfinite(state).all() or not torch.isfinite(readout).all():
                    raise NumericalGenerationError(
                        "typed batch produced nonfinite state or capture"
                    )
                states.append(state)
                nodes.append(
                    BatchGraphNode(
                        realized,
                        plan.pipelines[i],
                        fitted.calibration,
                        fitted.weights,
                        pipeline,
                        frozen_matrix(state.numpy()),
                        frozen_matrix(readout.numpy()),
                        start,
                        len(capture.freeze()),
                    )
                )
        result = TypedBatchGraphPass(
            request,
            plan,
            registry,
            tuple(nodes),
            tuple(captures),
            initial,
            tuple(
                snapshot_generator(r, byte_limit=request.raw_limits.state_bytes)
                for r in staged.values()
            ),
            ledger.freeze(),
            tuple(range(request.rows)),
        )
        function_record_cost(result, request.limits)
        return result
