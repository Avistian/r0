"""Literal source-stage boundaries, including the MSE rather than RMSE cutoff."""

import numpy as np
import pytest

from r0.modules.priors.lib.source_quality import (
    SourceQualityPolicy,
    assess_source_quality,
    quality_decision,
)


def test_kumo_exact_five_attempts_and_stage_retention() -> None:
    for stage in (1, 2, 3):
        p = SourceQualityPolicy("kumo", stage=stage)

        def decision(
            attempt: int,
            error: float,
            coin: float = 0.1,
            pvalue: float = 0.0,
            policy: SourceQualityPolicy = p,
        ):
            return quality_decision(
                policy,
                attempt=attempt,
                baseline_mse=1.0,
                model_mse=error,
                reliability_p=pvalue,
                retain_coin=coin,
            )

        for attempt in range(5):
            assert decision(attempt, 1.1) == "unlearnable"
            assert decision(attempt, 0.2, pvalue=0.05) == "unlearnable"
            assert decision(attempt, 0.05) == ("easy" if stage == 1 else "accepted")
            assert decision(attempt, 0.05, coin=0.5) == "easy"
            assert decision(attempt, 0.050001) == "accepted"
        assert decision(5, 1.1) == "accepted"
        assert decision(5, 0.0) == "accepted"


def test_structural_checks_and_literal_active_columns() -> None:
    x = np.column_stack((np.zeros(12), np.arange(12.0), np.arange(12.0) * 1e-8))
    context, query = np.arange(8), np.arange(8, 12)
    policy = SourceQualityPolicy(
        "op", signal_check=False, constant_tolerance=1e-6, minimum_context_class_fraction=0.2
    )
    y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    result = assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1)
    assert result.columns == (1,)
    assert result.reason == "imbalanced-context-classes"
    y[:8] = [0, 1] * 4
    assert assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1).accepted
    y[8:] = 0
    assert (
        assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1).reason
        == "class-split"
    )
    y[:] = 0
    assert (
        assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1).reason
        == "collapsed-context-classes"
    )
    y = np.zeros(12, dtype=np.float64)
    assert (
        assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1).reason
        == "regression-variation"
    )
    with pytest.raises(ValueError, match="complete context/query"):
        assess_source_quality(x, y, context, context, policy, attempt=0, retain_coin=0.1)


def test_frozen_signal_replay_never_refits(monkeypatch: pytest.MonkeyPatch) -> None:
    from r0.modules.priors.lib import tabicl_filter_backend

    x = np.arange(128.0).reshape(-1, 1)
    y = (x[:, 0] > 63).astype(np.int64)
    policy = SourceQualityPolicy("a1")
    c, q = np.arange(0, 128, 2), np.arange(1, 128, 2)
    original = assess_source_quality(x, y, c, q, policy, attempt=0, retain_coin=0.1)
    assert original.accepted

    def fail(*args: object, **kwargs: object):
        raise AssertionError("refitted frozen quality evidence")

    monkeypatch.setattr(tabicl_filter_backend, "fit_filter_forest", fail)
    replay = assess_source_quality(
        x,
        y,
        c,
        q,
        policy,
        attempt=0,
        retain_coin=0.1,
        frozen_filter=original.filter_record,
        replay=True,
    )
    assert replay == original


def test_extreme_finite_constant_regression_is_not_variation() -> None:
    x = np.arange(16.0).reshape(-1, 1)
    y = np.full(16, 1e308)
    with np.errstate(over="ignore", invalid="ignore"):
        result = assess_source_quality(
            x,
            y,
            np.arange(8),
            np.arange(8, 16),
            SourceQualityPolicy("kumo"),
            attempt=5,
            retain_coin=0.1,
        )
    assert result.reason == "regression-variation"
    varied = np.tile(np.array([-1e308, 1e308]), 8)
    with np.errstate(over="raise", invalid="raise"):
        result = assess_source_quality(
            varied[:, None],
            varied,
            np.arange(8),
            np.arange(8, 16),
            SourceQualityPolicy("kumo"),
            attempt=5,
            retain_coin=0.1,
        )
    assert result.accepted
