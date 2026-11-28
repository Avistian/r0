"""Shared transform-time parameter draws inside an enclosing raw ledger transaction."""

from dataclasses import dataclass, replace

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.joint_pipeline_plans import JointPipelinePrior, pipeline_scalar_request
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.joint_weight_plans import (
    JointWeightPlan,
    materialize_joint_weights,
    sample_joint_weights,
)
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.weight_vectors import WeightVector


@dataclass(frozen=True, slots=True)
class PipelineParameters:
    weights_plan: JointWeightPlan | None
    weights: WeightVector | None
    sigma: float
    pipeline: CausalNodePipeline


def draw_pipeline_parameters(
    pipeline: CausalNodePipeline,
    prior: JointPipelinePrior,
    context: JointSamplingContext,
    *,
    operation: str,
    raw_rng: np.random.Generator,
    capture: RawDrawLedger,
    limits: CausalLimits,
) -> PipelineParameters:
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
    weights = None
    factors: tuple[float, ...] = ()
    if weights_plan is not None:
        weights = materialize_joint_weights(
            weights_plan,
            context.freeze(),
            rng=raw_rng,
            limits=limits,
            capture=capture,
        )[0]
        values = np.asarray(weights.values(), dtype=np.float64)
        maximum = values.max()
        if not np.isfinite(values).all() or maximum <= 0:
            raise ValueError("pipeline redraw has zero or nonfinite channel weights")
        scaled = values / maximum
        factors = tuple(float(v) for v in scaled / np.sqrt(np.mean(scaled**2)))
    return PipelineParameters(
        weights_plan,
        weights,
        sigma,
        replace(pipeline, channel_importance=factors, node_importance=importance),
    )
