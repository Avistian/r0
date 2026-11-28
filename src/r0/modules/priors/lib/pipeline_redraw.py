"""Transform-time parameter redraw with retained first-fit transforms and named scope."""

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_pipeline, functional_record
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_decoding import pipeline_prior_from_dict
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePrior, pipeline_scalar_request
from r0.modules.priors.lib.joint_registry_decoding import joint_operation_registry_from_dict
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.joint_sampling_records import validate_name
from r0.modules.priors.lib.joint_weight_plans import (
    JointWeightPlan,
    materialize_joint_weights,
    sample_joint_weights,
)
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.weight_vectors import WeightVector

_LIMITS = CausalLimits()
_RAW = RawDrawLimits()


@dataclass(frozen=True, slots=True)
class PipelineRedraw:
    original: CausalNodePipeline
    prior: JointPipelinePrior
    source_registry: JointOperationRegistry
    operation: str
    weights_plan: JointWeightPlan | None
    weights: WeightVector | None
    sigma: float
    pipeline: CausalNodePipeline
    registry: JointOperationRegistry
    raw: tuple[RawDrawRecord, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    limits: CausalLimits
    raw_limits: RawDrawLimits
    version: str = "retained-fit-pipeline-redraw-v1"

    def validate_replay(self) -> None:
        pipeline_redraw_from_dict(asdict(self), limits=self.limits)


def redraw_node_pipeline(
    pipeline: CausalNodePipeline,
    prior: JointPipelinePrior,
    registry: JointOperationRegistry,
    *,
    operation: str,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    limits: CausalLimits = _LIMITS,
    raw_limits: RawDrawLimits = _RAW,
) -> PipelineRedraw:
    """Keep fitted standardization/L2/converters; redraw only transform-time parameters."""
    validate_name(operation, "redraw operation")
    if type(pipeline) is not CausalNodePipeline or type(prior) is not JointPipelinePrior:
        raise ValueError("pipeline redraw requires numerical fitted pipeline and source prior")
    if (
        bool(pipeline.channel_importance) != prior.channel_importance
        or (pipeline.l2 is not None) != prior.l2_normalization
    ):
        raise ValueError("pipeline first-fit switches differ from redraw prior")
    if pipeline.channels > min(limits.node_channels, limits.total_channels):
        raise ValueError("pipeline redraw width exceeds channel limits")
    metadata, storage = function_record_cost((pipeline, prior, registry), limits)
    reserved = metadata * 4 + pipeline.channels * 256
    if reserved >= limits.parameters or storage * 4 + 128 * reserved >= limits.working_bytes:
        raise ValueError("pipeline redraw aggregate budget exceeded before sampling")
    raw_limits = replace(
        raw_limits,
        numbers=min(raw_limits.numbers, limits.parameters - reserved),
        working_bytes=min(
            raw_limits.working_bytes, limits.working_bytes - storage * 4 - 128 * reserved
        ),
    )
    with raw_transactions({"named": named_rng, "raw": raw_rng}, None) as (staged, _):
        initial = tuple(
            snapshot_generator(r, byte_limit=raw_limits.state_bytes) for r in staged.values()
        )
        context = JointSamplingContext.from_registry(registry, staged["named"])
        with context.transaction(operation) as scope:
            weights_plan = (
                sample_joint_weights(
                    scope,
                    "weights",
                    width=pipeline.channels,
                    family=prior.weight_family,
                    scalarization=prior.scalarization,
                )
                if prior.channel_importance
                else None
            )
            sigma = (
                scope.numerical("sigma", pipeline_scalar_request("sigma")).values[0]
                if prior.gaussian_noise
                else 0.0
            )
            importance = (
                scope.numerical("importance", pipeline_scalar_request("importance")).values[0]
                if prior.node_importance
                else 1.0
            )
        final_registry = context.freeze_registry()
        capture = RawDrawLedger(limits=raw_limits)
        weights = None
        factors: tuple[float, ...] = ()
        if weights_plan is not None:
            weights = materialize_joint_weights(
                weights_plan,
                final_registry.decisions,
                rng=staged["raw"],
                limits=limits,
                capture=capture,
            )[0]
            values = np.asarray(weights.values(), dtype=np.float64)
            maximum = values.max()
            if not np.isfinite(values).all() or maximum <= 0:
                raise ValueError("pipeline redraw has zero or nonfinite channel weights")
            scaled = values / maximum
            factors = tuple(float(v) for v in scaled / np.sqrt(np.mean(scaled**2)))
        result = PipelineRedraw(
            pipeline,
            prior,
            registry,
            operation,
            weights_plan,
            weights,
            sigma,
            replace(pipeline, channel_importance=factors, node_importance=importance),
            final_registry,
            capture.freeze(),
            initial,
            tuple(
                snapshot_generator(r, byte_limit=raw_limits.state_bytes) for r in staged.values()
            ),
            limits,
            raw_limits,
        )
        function_record_cost(result, limits)
        capture.admit_limits(raw_limits)
        return result


def pipeline_redraw_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> PipelineRedraw:
    admit_function_metadata(data, limits)
    try:
        fields = functional_record(data, PipelineRedraw)
        if fields.get("version") != "retained-fit-pipeline-redraw-v1":
            raise ValueError("unsupported pipeline redraw version")
        declared = CausalLimits(**fields["limits"])
        if any(getattr(declared, name) > getattr(limits, name) for name in asdict(limits)):
            raise ValueError("pipeline redraw declared limits exceed caller limits")
        admit_function_metadata(data, declared)
        original = functional_pipeline(fields["original"])
        registry = joint_operation_registry_from_dict(fields["source_registry"], limits=declared)
        prior = pipeline_prior_from_dict(fields["prior"])
        raw_limits = RawDrawLimits(**fields["raw_limits"])
        if len(fields["initial"]) != 2 or len(fields["final"]) != 2:
            raise ValueError("pipeline redraw requires two stream snapshots")
        initial = tuple(GeneratorSnapshot(**item) for item in fields["initial"])
        replay = redraw_node_pipeline(
            original,
            prior,
            registry,
            operation=fields["operation"],
            named_rng=initial[0].restore(byte_limit=raw_limits.state_bytes),
            raw_rng=initial[1].restore(byte_limit=raw_limits.state_bytes),
            limits=declared,
            raw_limits=raw_limits,
        )
        if not construction_matches(replay, data):
            raise ValueError("pipeline redraw differs from complete replay")
        return replay
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed pipeline redraw receipt") from error
