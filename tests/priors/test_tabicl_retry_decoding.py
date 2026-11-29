"""Strict retry schema, stage budgets and retained replay without backend fits."""

import builtins
import json
from dataclasses import asdict, replace
from typing import Any

import pytest

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_filter import TabICLFilterOptions
from r0.modules.priors.lib.tabicl_retry_decoding import (
    tabicl_retried_source_from_dict,
    tabicl_retry_request_from_dict,
)
from r0.modules.priors.lib.tabicl_retry_records import TabICLRetriedSource
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_retry_sampling import sample_tabicl_retried_source
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest


def specification(
    family: str = "mlp",
    causal: bool = True,
    context: int = 8,
    classification: bool = False,
    enabled_filter: bool = False,
):
    source = TabICLSourceRequest(
        TabICLAddressing(0, 7, 3, 2),
        TabICLShapeOptions(
            min_features=2,
            max_features=4,
            min_seq_len=None,
            max_seq_len=16,
            min_train_size=context,
            max_train_size=context + 1,
        ),
        max_classes=2 if classification else 0,
        mechanism_policy=family,
        is_causal=causal,
        limits=CausalLimits(working_bytes=1024**3) if family == "tree" else CausalLimits(),
    )
    return TabICLRetryRequest(
        source,
        max_attempts=2,
        filters=TabICLFilterOptions(True, False, 1e6) if enabled_filter else None,
    )


@pytest.fixture(
    scope="module",
    params=[
        ("mlp", True, 8, False, False, 3),
        ("mlp", False, 8, False, False, 3),
        ("tree", True, 8, True, False, 5),
        ("mlp", True, 1, True, False, 3),
        ("mlp", True, 8, False, True, 3),
    ],
)
def sampled(request: pytest.FixtureRequest):
    family, causal, context, classification, enabled, task_id = request.param
    return sample_tabicl_retried_source(
        specification(family, causal, context, classification, enabled),
        task_id=task_id,
        episode_seed=33,
    )


def test_full_decoder_no_backend_and_retained_outcomes(
    sampled: TabICLRetriedSource, monkeypatch: pytest.MonkeyPatch
):
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any):
        if name.startswith(("sklearn", "xgboost")):
            raise AssertionError("archive decoding imported a fitting backend")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    payload = json.loads(json.dumps(asdict(sampled)))
    decoded = tabicl_retried_source_from_dict(payload, limits=sampled.limits)
    assert decoded == sampled
    assert decoded.accepted is sampled.accepted
    assert decoded.exhausted is sampled.exhausted
    if sampled.request.filters is not None:
        assert len(decoded.attempts) == 2
        assert decoded.exhausted
        assert all(
            a.filter_record is not None and a.filter_record.reason == "trivial"
            for a in decoded.attempts
        )
    if sampled.shape.context_rows == 1:
        assert decoded.exhausted
        assert [len(a.postprocess.raw) for a in decoded.attempts] == [10, 10]
    payload["attempts"][0]["postprocess"]["input_id"] = "tampered"
    with pytest.raises(ValueError, match="replay|identity"):
        tabicl_retried_source_from_dict(payload, limits=sampled.limits)


def test_corruption_and_budget_preflight_before_inner_decode(
    sampled: TabICLRetriedSource, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_retry_decoding as module

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("inner decode reached before outer rejection")

    for name in (
        "tabicl_subgroup_tree_from_dict",
        "tabicl_causal_mlp_from_dict",
        "tabicl_converted_mlp_from_dict",
    ):
        monkeypatch.setattr(module, name, forbidden)
    payload = json.loads(json.dumps(asdict(sampled)))
    mutations: tuple[tuple[str, Any], ...] = (
        ("version", "unknown"),
        ("attempts", []),
        ("task_id", True),
    )
    for key, value in mutations:
        changed = dict(payload)
        changed[key] = value
        with pytest.raises(ValueError, match="version|count|identity|task|address"):
            tabicl_retried_source_from_dict(changed, limits=sampled.limits)
    changed = dict(payload, extra="unknown")
    with pytest.raises(ValueError, match="fields"):
        tabicl_retried_source_from_dict(changed, limits=sampled.limits)
    changed = json.loads(json.dumps(payload))
    changed["attempts"][0]["inner"]["version"] = "unknown"
    with pytest.raises(ValueError, match="family"):
        tabicl_retried_source_from_dict(changed, limits=sampled.limits)
    with pytest.raises(ValueError, match="limit|budget"):
        tabicl_retried_source_from_dict(payload, limits=CausalLimits(parameters=100))


def test_stage_caps_account_for_previous_attempts(sampled: TabICLRetriedSource):
    if len(sampled.attempts) == 1:
        return
    payload = json.loads(json.dumps(asdict(sampled)))
    first = payload["attempts"][0]["inner"]["options"]["limits"]
    second = payload["attempts"][1]["inner"]["options"]["limits"]
    assert second["parameters"] < first["parameters"]
    payload["attempts"][1]["inner"]["options"]["limits"] = first
    with pytest.raises(ValueError, match="limit|budget"):
        tabicl_retried_source_from_dict(payload, limits=sampled.limits)


def test_request_strict_nested_schema_and_budget():
    request = specification(enabled_filter=True)
    payload = json.loads(json.dumps(asdict(request)))
    assert tabicl_retry_request_from_dict(payload) == request
    for field, value in [
        ("version", "wrong"),
        ("max_attempts", True),
        ("exhaustion", "retry-more"),
    ]:
        changed = dict(payload)
        changed[field] = value
        with pytest.raises(ValueError, match="version|request"):
            tabicl_retry_request_from_dict(changed)
    changed = json.loads(json.dumps(payload))
    changed["filters"]["limits"]["parameters"] -= 1
    with pytest.raises(ValueError, match="budgets"):
        tabicl_retry_request_from_dict(changed)
    changed = json.loads(json.dumps(payload))
    changed["filters"]["extra"] = False
    with pytest.raises(ValueError, match="fields"):
        tabicl_retry_request_from_dict(changed)
    small = replace(request.source.limits, parameters=request.source.limits.parameters - 1)
    with pytest.raises(ValueError, match="limits"):
        tabicl_retry_request_from_dict(payload, limits=small)
