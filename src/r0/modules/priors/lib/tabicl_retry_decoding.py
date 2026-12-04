"""Strict whole-table retry archives; reconstruction never fits a backend."""

from dataclasses import fields
from typing import Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.tabicl_addressed_source_output import (
    generate_source_inner,
    tabicl_source_request_from_dict,
)
from r0.modules.priors.lib.tabicl_causal_output import tabicl_causal_mlp_from_dict
from r0.modules.priors.lib.tabicl_class_count import (
    sample_tabicl_class_count_record,
    tabicl_class_count_from_dict,
)
from r0.modules.priors.lib.tabicl_converted_output import tabicl_converted_mlp_from_dict
from r0.modules.priors.lib.tabicl_filter import TabICLFilterOptions
from r0.modules.priors.lib.tabicl_filter_decoding import tabicl_filter_from_dict
from r0.modules.priors.lib.tabicl_postprocess_decoding import tabicl_postprocess_from_dict
from r0.modules.priors.lib.tabicl_retry_addressing import retry_mechanism_address
from r0.modules.priors.lib.tabicl_retry_records import (
    TabICLRetriedSource,
    TabICLRetryAttempt,
    retry_stage_limits,
)
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_shape_decoding import tabicl_shape_from_dict
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape
from r0.modules.priors.lib.tabicl_source_binding import SourceInner, source_subgroup
from r0.modules.priors.lib.tabicl_subgroup_tree_output import tabicl_subgroup_tree_from_dict

_DEFAULT = CausalLimits()


def tabicl_retry_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLRetryRequest:
    admit_function_metadata(data, limits)
    if type(data) is dict and data.get("version") == "tabicl-retry-request-context-v2":
        values = gp_fields({**data, "version": "tabicl-retry-request-r0-v1"}, TabICLRetryRequest)
        values["version"] = "tabicl-retry-request-context-v2"
    else:
        values = gp_fields(data, TabICLRetryRequest)
    values["source"] = tabicl_source_request_from_dict(values["source"], limits=limits)
    if values["filters"] is not None:
        settings = gp_fields(values["filters"], TabICLFilterOptions)
        cap = CausalLimits(**gp_fields(settings["limits"], CausalLimits))
        if any(getattr(cap, field.name) > getattr(limits, field.name) for field in fields(limits)):
            raise ValueError("retry filter exceeds caller limits")
        settings["limits"] = cap
        values["filters"] = TabICLFilterOptions(**settings)
    return TabICLRetryRequest(**values)


def tabicl_retried_source_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLRetriedSource:
    admit_function_metadata(data, limits)
    try:
        values = gp_fields(data, TabICLRetriedSource)
        request = tabicl_retry_request_from_dict(values["request"], limits=limits)
        source = request.source
        address = source.addressing.address(values["task_id"], episode_seed=values["episode_seed"])
        shape = tabicl_shape_from_dict(values["shape"], limits=source.limits)
        classes = tabicl_class_count_from_dict(values["class_count"], limits=source.limits)
        expected_shape = sample_tabicl_shape(source.shape_options, address)
        expected_classes = sample_tabicl_class_count_record(
            source.max_classes, rng=address.rng("class-count"), raw_limits=source.raw_limits
        )
        if not exact_frozen_equal((shape, classes), (expected_shape, expected_classes)):
            raise ValueError("retry shared shape/classes differ from original identity")
        shape.carrier_task()
        raw_attempts = values["attempts"]
        if (
            type(raw_attempts) not in (list, tuple)
            or not 1 <= len(raw_attempts) <= request.max_attempts
        ):
            raise ValueError("invalid retry archive attempt count")
        subgroup = source_subgroup(source, address)
        expected_version = (
            "tabicl-subgroup-tree-v1"
            if subgroup.mechanism == "tree"
            else "tabicl-causal-mlp-v1"
            if source.is_causal
            else "tabicl-converted-mlp-v1"
        )
        envelope = (request, values["task_id"], values["episode_seed"], shape, classes)
        attempts: list[TabICLRetryAttempt] = []
        for index, raw in enumerate(raw_attempts):
            attempt = gp_fields(raw, TabICLRetryAttempt)
            retained = (*envelope, tuple(attempts))
            cap = retry_stage_limits(retained, source.limits)
            inner_data = attempt["inner"]
            if type(inner_data) is not dict:
                raise ValueError("retry archive inner family differs from shared subgroup")
            inner_data = cast(dict[str, Any], inner_data)
            if inner_data.get("version") != expected_version:
                raise ValueError("retry archive inner family differs from shared subgroup")
            inner: SourceInner
            if expected_version == "tabicl-subgroup-tree-v1":
                inner = tabicl_subgroup_tree_from_dict(inner_data, limits=cap)
            elif expected_version == "tabicl-causal-mlp-v1":
                inner = tabicl_causal_mlp_from_dict(inner_data, limits=cap)
            else:
                inner = tabicl_converted_mlp_from_dict(inner_data, limits=cap)
            mechanism = retry_mechanism_address(address, index)
            table = generate_source_inner(
                inner, seed=mechanism.episode_seed, task_id=address.task_id
            )
            inputs, targets = table.inputs.numpy(), table.targets.numpy()
            post_cap = retry_stage_limits((*retained, inner), source.limits)
            post = tabicl_postprocess_from_dict(
                attempt["postprocess"], inputs, targets, limits=post_cap
            )
            x, y = post.apply(inputs, targets)
            if request.context_only:
                x, y = x[: shape.context_rows], y[: shape.context_rows]
            eligible = post.valid and index <= 5
            filtered = None
            if eligible:
                if attempt["filter_record"] is None:
                    raise ValueError("eligible retry requires retained filter evidence")
                filter_cap = retry_stage_limits((*retained, inner, post), source.limits)
                filtered = tabicl_filter_from_dict(
                    attempt["filter_record"], x, y, limits=filter_cap
                )
            elif attempt["filter_record"] is not None:
                raise ValueError("ineligible retry retained a filter")
            decoded = TabICLRetryAttempt(inner, post, filtered)
            if decoded.accepted and index < len(raw_attempts) - 1:
                raise ValueError("retry archive continued after acceptance")
            attempts.append(decoded)
        return TabICLRetriedSource(
            request,
            address.task_id,
            address.episode_seed,
            shape,
            classes,
            tuple(attempts),
            values["version"],
        )
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed retry source archive") from error
