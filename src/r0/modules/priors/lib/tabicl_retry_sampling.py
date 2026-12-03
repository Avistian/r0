"""Whole-table retries with fixed source controls and fresh mechanism streams."""

from dataclasses import replace

from r0.modules.priors.lib.tabicl_addressed_source_output import generate_source_inner
from r0.modules.priors.lib.tabicl_class_count import sample_tabicl_class_count_record
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_filter import sample_tabicl_filter
from r0.modules.priors.lib.tabicl_postprocess import (
    TabICLPostprocessOptions,
    sample_tabicl_postprocess,
)
from r0.modules.priors.lib.tabicl_retry_addressing import (
    retry_mechanism_address,
    retry_postprocess_rng,
)
from r0.modules.priors.lib.tabicl_retry_execution import run_retry_attempts
from r0.modules.priors.lib.tabicl_retry_records import (
    TabICLRetriedSource,
    TabICLRetryAttempt,
    retry_stage_limits,
)
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape
from r0.modules.priors.lib.tabicl_source_binding import sample_source_inner, source_subgroup


def sample_tabicl_retried_source(
    request: TabICLRetryRequest, *, task_id: int, episode_seed: int
) -> TabICLRetriedSource:
    if type(request) is not TabICLRetryRequest:
        raise ValueError("retry sampling requires its exact request")
    request.__post_init__()
    source = request.source
    address = source.addressing.address(task_id, episode_seed=episode_seed)
    shape = sample_tabicl_shape(source.shape_options, address)
    shape.carrier_task()
    subgroup = source_subgroup(source, address)
    classes = sample_tabicl_class_count_record(
        source.max_classes, rng=address.rng("class-count"), raw_limits=source.raw_limits
    )
    envelope = request, task_id, episode_seed, shape, classes
    previous: list[TabICLRetryAttempt] = []

    def build(index: int, filter_eligible: bool) -> TabICLRetryAttempt:
        retained = (*envelope, tuple(previous))
        cap = retry_stage_limits(retained, source.limits)
        options = TabICLConversionOptions(
            shape.max_features,
            classes.classes,
            str(subgroup.group.switch("multiclass_type")),
            limits=cap,
            raw_limits=source.raw_limits,
        )
        mechanism = retry_mechanism_address(address, index)
        inner = sample_source_inner(subgroup, shape, options, mechanism)
        raw = generate_source_inner(inner, seed=mechanism.episode_seed, task_id=task_id)
        post_cap = retry_stage_limits((*retained, inner), source.limits)
        post = sample_tabicl_postprocess(
            raw.inputs.numpy(),
            raw.targets.numpy(),
            TabICLPostprocessOptions(
                shape.features,
                shape.context_rows,
                classes.classes == 0,
                limits=post_cap,
                raw_limits=source.raw_limits,
                version=request.postprocess_version,
            ),
            rng=retry_postprocess_rng(address, index),
        )
        filtered = None
        if post.valid and filter_eligible:
            x, y = post.apply(raw.inputs.numpy(), raw.targets.numpy())
            if request.context_only:
                x, y = x[: shape.context_rows], y[: shape.context_rows]
            filter_cap = retry_stage_limits((*retained, inner, post), source.limits)
            filtered = sample_tabicl_filter(
                x,
                y,
                replace(request.filter_options, limits=filter_cap),
                is_classif=classes.classes != 0,
            )
        attempt = TabICLRetryAttempt(inner, post, filtered)
        previous.append(attempt)
        return attempt

    attempts = run_retry_attempts(request, build=build, accepted=lambda attempt: attempt.accepted)
    return TabICLRetriedSource(request, task_id, episode_seed, shape, classes, attempts)
