"""Identity-bound actual populations continued from accepted I2 proposals."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from r0.modules.priors.lib.batch_continuation import BatchGraphContinuation, append_batch_pass
from r0.modules.priors.lib.batch_graph_materialization import materialize_planned_batch
from r0.modules.priors.lib.batch_graph_pass import BatchGraphPass, batch_groups
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.geometry_parent_request import GeometryParentRequest
from r0.modules.priors.lib.geometry_pipeline_request import GeometryPipelineRequest
from r0.modules.priors.lib.i2_geometry import (
    I2GeometryRequest,
    I2ParentGeometryRequest,
    I2PipelineGeometryRequest,
    plan_i2_geometry_tail,
)
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import SampledI2GraphProposals
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePrior
from r0.modules.priors.lib.raw_draw_capture import raw_transactions


@dataclass(frozen=True, slots=True)
class I2BatchGeometryRequest:
    source: I2GeometryRequest
    later_rows: tuple[int, ...] = ()
    version: str = "i2-actual-batch-request-v1"

    def __post_init__(self) -> None:
        if self.version != "i2-actual-batch-request-v1" or type(self.source) not in (
            I2PipelineGeometryRequest,
            I2ParentGeometryRequest,
        ):
            raise ValueError("I2 batch requires a pipeline or parent source request")
        self.source.__post_init__()
        geometry = self.source.geometry
        if (
            not isinstance(geometry, GeometryPipelineRequest | GeometryParentRequest)
            or type(geometry.pipeline_prior) is not JointPipelinePrior
            or geometry.calibration_rows != geometry.task.rows
        ):
            raise ValueError(
                "I2 batch requires actual row calibration and its numeric pipeline prior"
            )
        if (
            type(self.later_rows) is not tuple
            or len(self.later_rows) > 4
            or any(
                type(v) is not int or not geometry.task.context_rows < v <= 20_000
                for v in self.later_rows
            )
        ):
            raise ValueError("I2 batch later populations require bounded declared row counts")

    @property
    def task(self):
        return (
            replace(self.source.geometry.task, rows=self.later_rows[-1])
            if self.later_rows
            else self.source.geometry.task
        )

    @property
    def limits(self):
        return self.source.limits


@dataclass(frozen=True, slots=True)
class SampledI2BatchGeometry:
    request: I2BatchGeometryRequest
    proposals: SampledI2GraphProposals
    first: BatchGraphPass | None
    continuation: BatchGraphContinuation | None
    initial: tuple[GeneratorSnapshot, ...]
    seed: int
    task_id: int
    version: str = "sampled-i2-actual-batch-v1"

    @property
    def task(self):
        return self.request.task

    @property
    def limits(self):
        return self.request.limits

    @property
    def accepted(self):
        return self.proposals.accepted

    @property
    def exhausted(self):
        return self.proposals.exhausted

    @property
    def graph(self):
        return self.first

    @property
    def inputs(self):
        if self.first is None:
            raise ValueError("exhausted I2 batch has no population")
        return self.continuation.inputs if self.continuation else self.first.inputs

    @property
    def scores(self):
        if self.first is None:
            raise ValueError("exhausted I2 batch has no population")
        return self.continuation.scores if self.continuation else self.first.scores

    @property
    def final(self):
        if self.continuation is not None:
            return self.continuation.latest.final
        return (
            self.first.final
            if self.first is not None
            else (*self.proposals.final, *self.initial[2:])
        )

    def validate_custody(self) -> None:
        from r0.modules.priors.lib.i2_batch_output import i2_batch_from_dict

        i2_batch_from_dict(asdict(self), limits=self.limits)


def sample_i2_batch_geometry(
    request: I2BatchGeometryRequest,
    *,
    seed: int,
    task_id: int,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> SampledI2BatchGeometry:
    if type(request) is not I2BatchGeometryRequest:
        raise ValueError("I2 batch requires its exact frozen request")
    request.__post_init__()
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("I2 batch requires exact seed/task identity")
    with raw_transactions(
        {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}, None
    ) as (streams, _):
        initial = tuple(
            snapshot_generator(s, byte_limit=request.source.proposals.raw_limits.state_bytes)
            for s in streams.values()
        )
        proposals = sample_i2_graph_proposals(
            request.source.proposals, named_rng=streams["named"], raw_rng=streams["raw"]
        )
        first = None
        continuation = None
        if proposals.accepted:
            _, _, graph_request, plan, registry, named_final, pipelines = plan_i2_geometry_tail(
                request.source, proposals, initial
            )
            graph_request = replace(graph_request, noise=(), authored_pipelines=())
            batch_groups(graph_request)
            geometry = request.source.geometry
            assert isinstance(geometry, GeometryPipelineRequest | GeometryParentRequest)
            assert geometry.pipeline_prior is not None
            streams["named"].bit_generator.state = named_final.restore(
                byte_limit=request.source.proposals.raw_limits.state_bytes
            ).bit_generator.state
            first = materialize_planned_batch(
                graph_request,
                pipeline_prior=geometry.pipeline_prior,
                composition=geometry.composition
                if isinstance(geometry, GeometryParentRequest)
                else None,
                plan=plan,
                pipelines=pipelines,
                registry=registry,
                staged=streams,
                initial=(*proposals.final, *initial[2:]),
                enclosed=True,
            )
            for rows in request.later_rows:
                continuation = append_batch_pass(
                    first, continuation.passes if continuation else (), rows
                )
        result = SampledI2BatchGeometry(
            request, proposals, first, continuation, initial, seed, task_id
        )
        function_record_cost(result, request.limits)
        result.validate_custody()
        for stream, state in zip(streams.values(), result.final, strict=True):
            stream.bit_generator.state = state.restore(
                byte_limit=request.source.proposals.raw_limits.state_bytes
            ).bit_generator.state
        return result
