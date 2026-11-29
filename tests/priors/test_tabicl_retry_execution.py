"""Source loop boundaries, exhausted evidence and operational failure semantics."""

from dataclasses import replace
from typing import Any

import pytest

from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_retry_execution import (
    TabICLRetryExhausted,
    run_retry_attempts,
)
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest


def request(**kwargs: Any):
    return TabICLRetryRequest(
        TabICLSourceRequest(TabICLAddressing(0), TabICLShapeOptions()), **kwargs
    )


def test_source_exhaustion_retains_all_100_and_filters_only_first_six():
    result = run_retry_attempts(request(), build=lambda i, f: (i, f), accepted=lambda _: False)
    assert result == tuple((i, i < 6) for i in range(100))


@pytest.mark.parametrize("success", [0, 5, 6, 99])
def test_stops_at_first_accepted_table(success: int):
    calls: list[int] = []

    def build(i: int, eligible: bool):
        calls.append(i)
        return i, eligible

    result = run_retry_attempts(request(), build=build, accepted=lambda item: item[0] == success)
    assert calls == list(range(success + 1))
    assert len(result) == success + 1


def test_strict_exhaustion_retains_failed_candidates():
    with pytest.raises(TabICLRetryExhausted) as exc:
        run_retry_attempts(
            request(max_attempts=3, exhaustion="raise"),
            build=lambda i, _: i,
            accepted=lambda _: False,
        )
    assert exc.value.attempts == (0, 1, 2)


def test_resource_error_is_not_converted_into_a_bad_table_retry():
    calls: list[int] = []
    failure = MemoryError("prefit resource admission")

    def build(i: int, _: bool):
        calls.append(i)
        raise failure

    with pytest.raises(MemoryError) as exc:
        run_retry_attempts(request(), build=build, accepted=lambda _: False)
    assert exc.value is failure
    assert calls == [0]


@pytest.mark.parametrize("cap", [0, 101, True, 1.5])
def test_invalid_attempt_caps(cap: Any):
    with pytest.raises(ValueError, match="invalid TabICL retry request"):
        request(max_attempts=cap)


def test_default_filter_inherits_source_budget():
    original = request()
    source = replace(original.source, limits=replace(original.source.limits, parameters=12345))
    assert TabICLRetryRequest(source).filter_options.limits == source.limits
