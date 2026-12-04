"""Explicit source-quality gates; unknown paper thresholds remain caller choices."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_filter import (
    TabICLFilterOptions,
    TabICLFilterRecord,
    sample_tabicl_filter,
)

_DEFAULT_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class SourceQualityPolicy:
    """Kumo disclosed stage rule, or authored OP/A1 structural/signal thresholds.

    Reliability uses r0's retained 200-bootstrap OOB diagnostic (p < .05),
    whose precise bootstrap law is not disclosed by Kumo or A1.
    """

    profile: str
    stage: int = 1
    max_attempts: int = 100
    minimum_active_features: int = 1
    constant_tolerance: float = 0.0
    minimum_context_class_fraction: float = 0.0
    minimum_regression_std: float = 0.0
    require_class_match: bool = True
    signal_check: bool = True
    version: str = "source-quality-policy-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version not in ("source-quality-policy-r0-v1", "source-quality-policy-context-v2")
            or self.profile not in ("kumo", "op", "a1")
            or type(self.stage) is not int
            or self.stage not in (1, 2, 3)
            or type(self.max_attempts) is not int
            or not 1 <= self.max_attempts <= 100
            or type(self.minimum_active_features) is not int
            or not 1 <= self.minimum_active_features <= 256
            or type(self.require_class_match) is not bool
            or type(self.signal_check) is not bool
        ):
            raise ValueError("invalid source quality policy")
        for value in (
            self.constant_tolerance,
            self.minimum_context_class_fraction,
            self.minimum_regression_std,
        ):
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError("quality thresholds must be finite nonnegative numbers")
        if self.minimum_context_class_fraction > 0.5:
            raise ValueError("minimum class fraction cannot exceed one half")
        if self.context_only and self.require_class_match:
            raise ValueError("context-only quality cannot require query class matching")
        if self.profile == "kumo" and (
            self.constant_tolerance != 0
            or self.minimum_active_features != 1
            or self.minimum_context_class_fraction != 0
            or (not self.context_only and not self.require_class_match)
            or not self.signal_check
        ):
            raise ValueError("Kumo requires constant removal, class matching and signal checks")

    @property
    def context_only(self) -> bool:
        """Whether selection is isolated from episode query labels and values."""
        return self.version == "source-quality-policy-context-v2"


def quality_decision(
    policy: SourceQualityPolicy,
    *,
    attempt: int,
    baseline_mse: float,
    model_mse: float,
    reliability_p: float,
    retain_coin: float,
) -> str:
    """Independent stage decision; attempt is zero-based, exactly 0..4 eligible."""
    policy.__post_init__()
    if type(attempt) is not int or not 0 <= attempt < policy.max_attempts:
        raise ValueError("invalid source quality attempt")
    values = (baseline_mse, model_mse, reliability_p, retain_coin)
    if any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in values):
        raise ValueError("quality statistics must be finite and nonnegative")
    if not 0 <= reliability_p <= 1 or not 0 <= retain_coin < 1:
        raise ValueError("invalid quality probability or retention coin")
    if not policy.signal_check or (policy.profile == "kumo" and attempt >= 5):
        return "accepted"
    if baseline_mse <= 0 or reliability_p >= 0.05 or model_mse >= baseline_mse:
        return "unlearnable"
    if policy.profile == "kumo" and model_mse <= 0.05 * baseline_mse:
        return "easy" if policy.stage == 1 or retain_coin >= 0.5 else "accepted"
    return "accepted"


def regression_variation(values: NDArray[np.float64], threshold: float) -> bool:
    """Compare standard deviation without overflowing a finite constant mean."""
    scale = float(np.max(np.abs(values)))
    if scale == 0:
        return False
    with np.errstate(over="ignore", under="ignore"):
        normalized_threshold = np.float64(threshold) / scale
    return bool(np.std(values / scale) > normalized_threshold)


@dataclass(frozen=True, slots=True)
class SourceQualityResult:
    columns: tuple[int, ...]
    reason: str
    filter_record: TabICLFilterRecord | None

    @property
    def accepted(self) -> bool:
        return self.reason == "accepted"


def assess_source_quality(
    inputs: NDArray[np.float64],
    targets: NDArray[np.float64] | NDArray[np.int64],
    context: NDArray[np.int64],
    query: NDArray[np.int64],
    policy: SourceQualityPolicy,
    *,
    attempt: int,
    retain_coin: float,
    limits: CausalLimits = _DEFAULT_LIMITS,
    frozen_filter: TabICLFilterRecord | None = None,
    replay: bool = False,
) -> SourceQualityResult:
    """Prune near constants and assess structure, then optional frozen OOB evidence."""
    policy.__post_init__()
    if type(limits) is not CausalLimits or type(replay) is not bool:
        raise ValueError("quality requires exact limits and replay flag")
    limits.__post_init__()
    if any(type(value) is not np.ndarray for value in (inputs, targets, context, query)):
        raise ValueError("quality requires exact NumPy arrays")
    if frozen_filter is not None and type(frozen_filter) is not TabICLFilterRecord:
        raise ValueError("quality requires its exact frozen filter")
    # Validate attempt/coin even when a cheap structural gate rejects before fitting.
    quality_decision(
        policy,
        attempt=attempt,
        baseline_mse=1.0,
        model_mse=0.5,
        reliability_p=0.0,
        retain_coin=retain_coin,
    )
    if (
        inputs.dtype != np.float64
        or inputs.ndim != 2
        or min(inputs.shape) < 1
        or targets.shape != (len(inputs),)
        or targets.dtype not in (np.dtype("float64"), np.dtype("int64"))
        or not np.isfinite(inputs).all()
        or not np.isfinite(targets).all()
        or context.dtype != np.int64
        or query.dtype != np.int64
        or context.ndim != 1
        or query.ndim != 1
        or min(len(context), len(query)) < 1
        or not np.array_equal(np.sort(np.concatenate((context, query))), np.arange(len(inputs)))
    ):
        raise ValueError("quality gate requires finite arrays and a complete context/query split")
    if inputs.nbytes * 16 > limits.working_bytes:
        raise ValueError("quality arrays exceed working budget")
    # For finite endpoints an overflowing range is genuinely larger than every
    # finite allowed tolerance; suppress only this harmless subtraction overflow.
    with np.errstate(over="ignore"):
        ranges = np.ptp(inputs[context] if policy.context_only else inputs, axis=0)
    columns = tuple(int(i) for i in np.flatnonzero(ranges > policy.constant_tolerance))
    reason = "accepted"
    if len(columns) < policy.minimum_active_features:
        reason = "few-active-features"
    elif targets.dtype == np.int64:
        labels, counts = np.unique(targets[context], return_counts=True)
        if len(labels) < 2:
            reason = "collapsed-context-classes"
        elif counts.min() / len(context) < policy.minimum_context_class_fraction:
            reason = "imbalanced-context-classes"
        elif policy.require_class_match and not np.array_equal(labels, np.unique(targets[query])):
            reason = "class-split"
    elif any(
        not regression_variation(
            targets[rows].astype(np.float64, copy=False), policy.minimum_regression_std
        )
        for rows in ((context,) if policy.context_only else (context, query))
    ):
        reason = "regression-variation"
    eligible = (
        reason == "accepted" and policy.signal_check and (policy.profile != "kumo" or attempt < 5)
    )
    if not eligible:
        if frozen_filter is not None:
            raise ValueError("ineligible quality attempt contains a filter")
        return SourceQualityResult(columns, reason, None)
    x = inputs[context][:, columns].copy() if policy.context_only else inputs[:, columns].copy()
    signal_targets = targets[context] if policy.context_only else targets
    options = TabICLFilterOptions(filter_unpredictable_datasets=True, limits=limits)
    if replay:
        if frozen_filter is None or frozen_filter.options != options:
            raise ValueError("quality replay requires its exact frozen filter")
        frozen_filter.validate_replay(x, signal_targets)
        record = frozen_filter
    else:
        if frozen_filter is not None:
            raise ValueError("fresh quality assessment cannot supply a frozen filter")
        record = sample_tabicl_filter(
            x, signal_targets, options, is_classif=targets.dtype == np.int64
        )
    assert record.statistics is not None
    stats = record.statistics
    reason = quality_decision(
        policy,
        attempt=attempt,
        baseline_mse=stats.baseline_mse,
        model_mse=stats.forest_mse,
        reliability_p=stats.pvalue,
        retain_coin=retain_coin,
    )
    return SourceQualityResult(columns, reason, record)
