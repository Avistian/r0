"""Later graph passes: fresh roots and parameters, retained descendant and converter fits."""

from dataclasses import asdict, dataclass, replace

import torch

from r0.modules.priors.lib.batch_graph_pass import BatchGraphPass
from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.generation_errors import NumericalGenerationError
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_function_plans import JointFunctionPlan
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.joint_root_admission import (
    admit_root_realization,
    function_evaluation_channels,
)
from r0.modules.priors.lib.joint_root_plans import sample_joint_root
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    materialize_joint_root,
)
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.parent_composition_plans import ParentFunctionPlan
from r0.modules.priors.lib.pipeline_redraw_kernel import (
    PipelineParameters,
    draw_pipeline_parameters,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.weight_geometry import Matrix


@dataclass(frozen=True, slots=True)
class ContinuedCategory:
    variable: int
    node: int
    categories: tuple[int, ...]
    scores: Matrix
    probabilities: Matrix
    uniforms: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ContinuedNode:
    root: JointRootRealization | None
    parameters: PipelineParameters
    state: Matrix
    readout: Matrix


@dataclass(frozen=True, slots=True)
class GraphPassDraw:
    index: int
    rows: int
    nodes: tuple[ContinuedNode, ...]
    categories: tuple[ContinuedCategory, ...]
    registry: JointOperationRegistry
    raw: tuple[RawDrawRecord, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    version: str = "retained-fit-graph-pass-v1"


@dataclass(frozen=True, slots=True)
class BatchGraphContinuation:
    first: BatchGraphPass | TypedBatchGraphPass
    passes: tuple[GraphPassDraw, ...]
    version: str = "batch-graph-continuation-v1"

    @property
    def latest(self) -> GraphPassDraw:
        if not self.passes:
            raise ValueError("continuation requires a later graph pass")
        return self.passes[-1]

    def _typed_column(self, variable: int) -> tuple[float, ...]:
        assert isinstance(self.first, TypedBatchGraphPass)
        category = next((c for c in self.latest.categories if c.variable == variable), None)
        if category is not None:
            return tuple(float(v) for v in category.categories)
        spans = (*self.first.plan.layout.spans[0], *self.first.plan.layout.spans[1])
        node, channel, _ = spans[variable]
        return tuple(row[channel] for row in self.latest.nodes[node].readout)

    @property
    def inputs(self) -> Matrix:
        if isinstance(self.first, TypedBatchGraphPass):
            columns = tuple(
                self._typed_column(j) for j in range(len(self.first.request.vocabularies))
            )
            return tuple(tuple(c[row] for c in columns) for row in range(self.latest.rows))
        return tuple(
            tuple(self.latest.nodes[i].readout[row][j] for i, j in self.first.request.observed)
            for row in range(self.latest.rows)
        )

    @property
    def scores(self) -> Matrix:
        if isinstance(self.first, TypedBatchGraphPass):
            target = len(self.first.request.vocabularies)
            category = next((c for c in self.latest.categories if c.variable == target), None)
            return (
                category.scores
                if category is not None
                else tuple((v,) for v in self._typed_column(target))
            )
        return tuple(
            tuple(self.latest.nodes[i].readout[row][j] for i, j in self.first.request.target)
            for row in range(self.latest.rows)
        )

    @property
    def targets(self) -> tuple[float, ...]:
        if not isinstance(self.first, TypedBatchGraphPass):
            raise ValueError(
                "numerical continuation retains scores; targets require the task adapter"
            )
        return self._typed_column(len(self.first.request.vocabularies))

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.batch_continuation_decoding import batch_continuation_from_dict

        batch_continuation_from_dict(asdict(self), limits=self.first.request.limits)


def append_batch_pass(
    first: BatchGraphPass | TypedBatchGraphPass, history: tuple[GraphPassDraw, ...], rows: int
) -> BatchGraphContinuation:
    """Internal execution after the enclosing first fit/history has been verified."""
    if type(rows) is not int or not 1 <= rows <= 20_000:
        raise ValueError("continuation rows must be an integer in 1..20000")
    limits, raw_limits = first.request.limits, first.request.raw_limits
    plans = (
        first.plan.mechanisms.nodes if isinstance(first, TypedBatchGraphPass) else first.plan.nodes
    )
    prior = (
        first.request.pipeline_prior
        if isinstance(first, TypedBatchGraphPass)
        else first.pipeline_prior
    )
    metadata, storage = function_record_cost((first, history), limits)
    evaluation_channels = 0
    for node in plans:
        mechanism = node.mechanism
        if isinstance(mechanism, JointFunctionPlan):
            evaluation_channels += function_evaluation_channels(mechanism)
        elif isinstance(mechanism, ParentFunctionPlan):
            members = (
                *mechanism.children,
                *((mechanism.joint,) if mechanism.joint else ()),
                *((mechanism.reducer,) if mechanism.reducer else ()),
            )
            evaluation_channels += sum(function_evaluation_channels(m) for m in members)
    extra = 32 * rows * sum(node.width for node in plans)
    if isinstance(first, TypedBatchGraphPass):
        extra += rows * sum(
            len(c.fitted.converter.vocabulary) * (c.fitted.converter.width + 8)
            for c in first.categories
        )
        evaluation_channels += sum(
            function_evaluation_channels(c.fitted.plan.function)
            for c in first.categories
            if c.fitted.plan.function is not None
        )
    remaining = limits.parameters - 4 * metadata - extra
    work = limits.working_bytes - 4 * storage - 128 * extra - 16 * rows * evaluation_channels
    if remaining <= 0 or work <= 4 * raw_limits.state_bytes:
        raise ValueError("continuation aggregate retained population budget exceeded")
    raw_limits = replace(
        raw_limits,
        numbers=min(raw_limits.numbers, remaining // 2),
        working_bytes=min(raw_limits.working_bytes, work // 2, 32 * remaining),
    )
    initial = history[-1].final if history else first.final
    registry = history[-1].registry if history else first.registry
    generators = tuple(s.restore(byte_limit=raw_limits.state_bytes) for s in initial)
    named, raw, calibration, fit = generators
    context = JointSamplingContext.from_registry(registry, named)
    index = len(history) + 1
    ledger = RawDrawLedger(limits=raw_limits)
    nodes: list[ContinuedNode] = []
    categories: list[ContinuedCategory] = []
    states: list[torch.Tensor] = []
    with ledger.transactions({"raw": raw, "calibration": calibration, "fit": fit}) as (
        streams,
        capture,
    ):
        for i, (plan, original) in enumerate(zip(plans, first.nodes, strict=True)):
            root = None
            if not plan.parents:
                root_plan = sample_joint_root(
                    context,
                    f"pass-{index}-root-{i}",
                    width=plan.width,
                    calibration_rows=rows,
                    prior=first.request.root_prior,
                )
                report = admit_root_realization(root_plan, context.freeze(), limits)
                remaining -= 4 * report["parameters"]
                work -= 4 * report["estimated_working_bytes"]
                if remaining <= 0 or work <= 0:
                    raise ValueError("continued root exceeds remaining aggregate fit budget")
                root = materialize_joint_root(
                    root_plan,
                    context.freeze(),
                    rng=streams["raw"],
                    calibration_rng=streams["calibration"],
                    fit_rng=streams["fit"],
                    calibration_id=f"pass-{index}-root-{i}",
                    limits=limits,
                    capture=capture,
                )
                value = torch.tensor(root.outputs, dtype=torch.float64)
            else:
                incoming = torch.cat([states[p] for p in plan.parents], dim=1)
                mechanism = original.mechanism
                if isinstance(mechanism, JointRootRealization):
                    raise ValueError("descendant cannot carry a root mechanism")
                value = evaluate_admitted_function(mechanism.function, incoming)
            parameters = draw_pipeline_parameters(
                original.pipeline,
                prior,
                context,
                operation=f"pass-{index}-pipeline-{i}",
                raw_rng=streams["raw"],
                capture=capture,
                limits=limits,
            )
            evaluation = PipelineEvaluation(parameters.pipeline, i, None)
            state = evaluation.before_noise(value)
            if isinstance(first, TypedBatchGraphPass):
                for retained in (c for c in first.categories if c.node == i):
                    converter = retained.fitted.converter
                    uniforms = None
                    if converter.uses_uniforms:
                        uniforms = torch.tensor(
                            recorded_draw(
                                streams["raw"],
                                capture,
                                owner=(
                                    f"pass-{index}",
                                    f"node-{i}",
                                    f"category-{retained.variable}",
                                ),
                                role="emission-uniform",
                                distribution="random",
                                shape=(rows,),
                            ),
                            dtype=torch.float64,
                        )
                    emission = converter.apply(
                        state[:, converter.start : converter.stop], uniforms=uniforms
                    )
                    state[:, converter.start : converter.stop] = emission.state
                    categories.append(
                        ContinuedCategory(
                            retained.variable,
                            i,
                            tuple(int(v) for v in emission.categories),
                            frozen_matrix(emission.scores.numpy()),
                            frozen_matrix(emission.probabilities.numpy()),
                            () if uniforms is None else tuple(float(v) for v in uniforms),
                        )
                    )
            if prior.gaussian_noise:
                noise = recorded_draw(
                    streams["raw"],
                    capture,
                    owner=(f"pass-{index}", f"node-{i}"),
                    role="structural-noise",
                    distribution="normal",
                    shape=(rows, plan.width),
                )
                state = state + parameters.sigma * torch.tensor(noise, dtype=torch.float64)
            state, readout = evaluation.finish(state)
            if not torch.isfinite(state).all() or not torch.isfinite(readout).all():
                raise NumericalGenerationError(
                    "continued batch produced nonfinite state or readout"
                )
            states.append(state)
            nodes.append(
                ContinuedNode(
                    root, parameters, frozen_matrix(state.numpy()), frozen_matrix(readout.numpy())
                )
            )
    draw = GraphPassDraw(
        index,
        rows,
        tuple(nodes),
        tuple(categories),
        context.freeze_registry(),
        ledger.freeze(),
        initial,
        tuple(snapshot_generator(g, byte_limit=raw_limits.state_bytes) for g in generators),
    )
    result = BatchGraphContinuation(first, (*history, draw))
    function_record_cost(result, limits)
    return result


def continue_batch_graph(
    source: BatchGraphPass | TypedBatchGraphPass | BatchGraphContinuation,
    *,
    rows: int | None = None,
) -> BatchGraphContinuation:
    """Advance private copies of retained streams; earlier fits and history stay immutable."""
    if type(source) not in (BatchGraphPass, TypedBatchGraphPass, BatchGraphContinuation):
        raise ValueError("continuation requires a retained first pass or verified continuation")
    if rows is not None and (type(rows) is not int or not 1 <= rows <= 20_000):
        raise ValueError("continuation rows must be an integer in 1..20000")
    first = source.first if isinstance(source, BatchGraphContinuation) else source
    function_record_cost(source, first.request.limits)
    source.validate_replay()
    history = source.passes if isinstance(source, BatchGraphContinuation) else ()
    count = (
        rows
        if rows is not None
        else (
            first.request.rows
            if isinstance(first, TypedBatchGraphPass)
            else first.request.task.rows
        )
    )
    return append_batch_pass(first, history, count)
