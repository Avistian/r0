"""Independent actual-row graph populations keyed by campaign and dataset identity."""

from typing import Any

import numpy as np

from r0.modules.priors.lib.batch_continuation import continue_batch_graph
from r0.modules.priors.lib.batch_graph_pass import sample_batch_graph_pass
from r0.modules.priors.lib.batch_graph_task import BatchGraphRecipe
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.joint_pipeline_decoding import pipeline_prior_from_dict
from r0.modules.priors.lib.parent_composition_plans import ParentCompositionPrior
from r0.modules.priors.lib.sampled_graph_decoding import decode_joint_graph_request
from r0.modules.priors.lib.warmup_batch_task import WarmupBatchRecipe


def construct_batch_graph(
    fields: dict[str, Any], *, construction_seed: int, seed: int, task_id: int, limits: CausalLimits
) -> BatchGraphRecipe | WarmupBatchRecipe:
    """Four private streams; failed datasets never advance a later dataset's draws."""
    admit_function_metadata(fields, limits)
    fields = dict(fields)
    ensure_iid = fields.pop("ensure_iid", False)
    if type(ensure_iid) is not bool:
        raise ValueError("ensure_iid must be an explicit boolean")
    if (
        set(fields) != {"topology", "request", "pipeline_prior", "composition"}
        or fields.get("topology") != "actual-batch-graph"
    ):
        raise ValueError("batch construction requires request, pipeline prior and composition")
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (construction_seed, seed, task_id)):
        raise ValueError("batch construction identities must be bounded nonnegative integers")
    request = decode_joint_graph_request(fields["request"], limits)
    pipeline = pipeline_prior_from_dict(fields["pipeline_prior"])
    composition = (
        None if fields["composition"] is None else ParentCompositionPrior(**fields["composition"])
    )
    streams = [
        np.random.default_rng(s)
        for s in np.random.SeedSequence([construction_seed, seed, task_id]).spawn(4)
    ]
    batch = sample_batch_graph_pass(
        request,
        pipeline_prior=pipeline,
        composition=composition,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )
    if ensure_iid:
        return WarmupBatchRecipe(continue_batch_graph(batch), seed=seed, task_id=task_id)
    return BatchGraphRecipe(batch, seed=seed, task_id=task_id)


def construct_typed_batch_graph(
    fields: dict[str, Any], *, construction_seed: int, seed: int, task_id: int, limits: CausalLimits
):
    from r0.modules.priors.lib.batch_typed_graph import sample_typed_batch_graph_pass
    from r0.modules.priors.lib.converted_graph_decoding import converted_request_from_dict
    from r0.modules.priors.lib.typed_batch_task import TypedBatchGraphRecipe

    admit_function_metadata(fields, limits)
    fields = dict(fields)
    ensure_iid = fields.pop("ensure_iid", False)
    if type(ensure_iid) is not bool:
        raise ValueError("ensure_iid must be an explicit boolean")
    if (
        set(fields) != {"topology", "request"}
        or fields.get("topology") != "actual-typed-batch-graph"
    ):
        raise ValueError("typed batch construction requires its request")
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (construction_seed, seed, task_id)):
        raise ValueError("typed batch construction identities must be bounded nonnegative integers")
    request = converted_request_from_dict(fields["request"], limits=limits)
    streams = [
        np.random.default_rng(s)
        for s in np.random.SeedSequence([construction_seed, seed, task_id]).spawn(4)
    ]
    batch = sample_typed_batch_graph_pass(
        request,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )
    if ensure_iid:
        return WarmupBatchRecipe(continue_batch_graph(batch), seed=seed, task_id=task_id)
    return TypedBatchGraphRecipe(batch, seed=seed, task_id=task_id)
