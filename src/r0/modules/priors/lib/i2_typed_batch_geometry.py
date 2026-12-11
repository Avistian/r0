"""Typed actual-population I2 continuation, including retained-fit later passes."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from r0.modules.priors.lib.batch_continuation import BatchGraphContinuation, append_batch_pass
from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.i2_converted_geometry import (
    I2ConvertedGeometryRequest,
    converted_i2_tail,
)
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import SampledI2GraphProposals
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePrior
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.record_cost_scope import scoped_record_costs
from r0.modules.priors.lib.typed_batch_materialization import materialize_typed_batch_tail


@dataclass(frozen=True, slots=True)
class I2TypedBatchRequest:
    source: I2ConvertedGeometryRequest
    later_rows: tuple[int, ...] = ()
    version: str = "i2-typed-actual-batch-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "i2-typed-actual-batch-request-v1"
            or type(self.source) is not I2ConvertedGeometryRequest
        ):
            raise ValueError("typed I2 batch requires exact converted controls")
        self.source.__post_init__()
        g = self.source.geometry
        if g.rows != g.calibration_rows or type(g.pipeline_prior) is not JointPipelinePrior:
            raise ValueError("typed I2 batch requires actual rows and numeric preprocessing prior")
        if (
            type(self.later_rows) is not tuple
            or len(self.later_rows) > 4
            or any(
                type(n) is not int or not max(16, g.context_rows + 1) <= n <= 20_000
                for n in self.later_rows
            )
        ):
            raise ValueError("typed I2 later populations require bounded declared rows")

    @property
    def task(self):
        return (
            replace(self.source.task, rows=self.later_rows[-1])
            if self.later_rows
            else self.source.task
        )

    @property
    def limits(self):
        return self.source.limits


@dataclass(frozen=True, slots=True)
class SampledI2TypedBatch:
    request: I2TypedBatchRequest
    proposals: SampledI2GraphProposals
    first: TypedBatchGraphPass | None
    continuation: BatchGraphContinuation | None
    initial: tuple[GeneratorSnapshot, ...]
    seed: int
    task_id: int
    version: str = "sampled-i2-typed-actual-batch-v1"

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
    def task(self):
        return self.request.task

    @property
    def limits(self):
        return self.request.limits

    @property
    def final(self):
        return (
            self.continuation.latest.final
            if self.continuation
            else self.first.final
            if self.first
            else (*self.proposals.final, *self.initial[2:])
        )

    def validate_custody(self) -> None:
        from r0.modules.priors.lib.i2_typed_batch_decoding import i2_typed_batch_from_dict

        i2_typed_batch_from_dict(asdict(self), limits=self.limits)


@scoped_record_costs
def sample_i2_typed_batch(
    request: I2TypedBatchRequest,
    *,
    seed: int,
    task_id: int,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
):
    if type(request) is not I2TypedBatchRequest or any(
        type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)
    ):
        raise ValueError("typed I2 batch requires exact controls and identity")
    request.__post_init__()
    cap = request.source.proposals.raw_limits.state_bytes
    with raw_transactions(
        {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}, None
    ) as (streams, _):
        initial = tuple(snapshot_generator(s, byte_limit=cap) for s in streams.values())
        proposals = sample_i2_graph_proposals(
            request.source.proposals, named_rng=streams["named"], raw_rng=streams["raw"]
        )
        first = None
        continuation = None
        if proposals.accepted:
            converted, plan, registry, named_final = converted_i2_tail(
                request.source, proposals, initial
            )
            streams["named"].bit_generator.state = named_final.restore(
                byte_limit=cap
            ).bit_generator.state
            first = materialize_typed_batch_tail(
                converted, plan, registry, streams, (*proposals.final, *initial[2:]), enclosed=True
            )
            for rows in request.later_rows:
                continuation = append_batch_pass(
                    first, continuation.passes if continuation else (), rows
                )
        result = SampledI2TypedBatch(
            request, proposals, first, continuation, initial, seed, task_id
        )
        function_record_cost(result, request.limits)
        result.validate_custody()
        for stream, state in zip(streams.values(), result.final, strict=True):
            stream.bit_generator.state = state.restore(byte_limit=cap).bit_generator.state
        return result
