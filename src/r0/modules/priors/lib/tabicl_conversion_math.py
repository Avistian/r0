"""Deterministic pinned TabICL conversion operations, without sampling or retries.

Clean-room numerical contracts from tabicl@9530bd6/prior/_reg2cls.py.
Unlike its NaN-aware helpers, these operations reject nonfinite inputs. All
statistics use float64; upstream float32 bit identity is not claimed.
"""

import math

import numpy as np
from numpy.typing import NDArray


def _finite(values: NDArray[np.float64], dimensions: int) -> None:
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or values.ndim != dimensions
        or not values.size
        or not np.isfinite(values).all()
    ):
        raise ValueError("conversion requires nonempty finite float64 arrays of declared rank")


def _positive(value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("conversion bound must be finite and nonnegative")


def source_standardize(
    values: NDArray[np.float64], *, clip_value: float = 100.0
) -> NDArray[np.float64]:
    """Column sample SD floored at 1e-6, then clipping; singleton uses ddof=0."""
    _finite(values, 2)
    _positive(clip_value)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            mean = values.mean(axis=0)
            scale = np.maximum(values.std(axis=0, ddof=int(len(values) > 1)), 1e-6)
            result = np.clip((values - mean) / scale, -clip_value, clip_value)
        except FloatingPointError as error:
            raise ValueError("nonfinite standardization arithmetic") from error
    _finite(result, 2)
    return result


def source_outlier_clamp(
    values: NDArray[np.float64], *, threshold: float = 4.0
) -> NDArray[np.float64]:
    """Two-pass column bounds; recomputed SD retains the original row-count ddof.

    Empty retained columns fall back to the initial mean and zero SD; one
    retained value with ddof=1 also gives zero SD, as upstream's NaN fallback.
    """
    _finite(values, 2)
    _positive(threshold)
    result = np.empty_like(values)
    correction = int(len(values) > 1)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            for column in range(values.shape[1]):
                x = values[:, column]
                mean = float(x.mean())
                scale = max(float(x.std(ddof=correction)), 1e-6)
                retained = x[(x >= mean - threshold * scale) & (x <= mean + threshold * scale)]
                center = float(retained.mean()) if retained.size else mean
                spread = (
                    max(float(retained.std(ddof=correction)), 1e-6)
                    if retained.size > correction
                    else 0.0
                )
                result[:, column] = np.clip(
                    x, center - threshold * spread, center + threshold * spread
                )
        except FloatingPointError as error:
            raise ValueError("nonfinite outlier arithmetic") from error
    _finite(result, 2)
    return result


def boundary_labels(
    values: NDArray[np.float64], boundaries: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Count strict exceedances of explicit rank/value boundaries, retaining ties."""
    _finite(values, 1)
    _finite(boundaries, 1)
    # Counting one boundary at a time avoids a rows-by-classes temporary.
    labels = np.zeros(values.shape, dtype=np.int64)
    for boundary in boundaries:
        labels += values > boundary
    return labels


def permute_occupied_classes(
    labels: NDArray[np.int64], permutation: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Compress occupied labels then apply an explicit permutation; singleton unchanged."""
    if (
        type(labels) is not np.ndarray
        or labels.dtype != np.int64
        or labels.ndim != 1
        or not labels.size
        or np.any(labels < 0)
    ):
        raise ValueError("labels require a nonempty nonnegative int64 vector")
    occupied, inverse = np.unique(labels, return_inverse=True)
    if (
        type(permutation) is not np.ndarray
        or permutation.dtype != np.int64
        or permutation.shape != occupied.shape
        or not np.array_equal(np.sort(permutation), np.arange(len(occupied)))
    ):
        raise ValueError("permutation must cover exactly the occupied classes")
    return labels.copy() if len(occupied) == 1 else permutation[inverse]


def balanced_binary(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Strict comparison to the lower middle order statistic, matching torch.median."""
    _finite(values, 1)
    middle = (len(values) - 1) // 2
    median = np.partition(values, middle)[middle]
    return (values > median).astype(np.int64)
