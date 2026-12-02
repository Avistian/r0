"""Materialize typed ancestral pipelines atomically, with independent fit populations."""

import numpy as np

from r0.modules.priors.lib.converted_graph_planning import plan_converted_graph
from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph


def sample_converted_graph(
    request: ConvertedGraphRequest,
    *,
    named_rng: np.random.Generator,
    raw_rng: np.random.Generator,
    calibration_rng: np.random.Generator,
    fit_rng: np.random.Generator,
) -> SampledConvertedGraph:
    if type(request) is not ConvertedGraphRequest:
        raise ValueError("converted sampling requires its frozen request")
    with raw_transactions(
        {"named": named_rng, "raw": raw_rng, "calibration": calibration_rng, "fit": fit_rng}, None
    ) as (staged, _):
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
        plan = plan_converted_graph(request, context, staged["raw"])
        registry = context.freeze_registry()
        from r0.modules.priors.lib.converted_graph_materialization import materialize_converted_tail

        return materialize_converted_tail(request, plan, registry, staged, initial)
