"""Context-only FP32 arithmetic shared by row and compact packing."""

from fractions import Fraction

import numpy as np
from numpy.typing import NDArray


def timestamp_offset(value: int | float, origin: int | float) -> int | Fraction:
    # Preserve exact time differences at the input boundary, even when only
    # one timestamp is an integer. Fraction subtraction uses integer arithmetic.
    if isinstance(value, int) and isinstance(origin, int):
        return value - origin
    return Fraction(value) - Fraction(origin)


def fit(values: NDArray[np.float32]) -> tuple[np.float32, np.float32]:
    """Scale by a power of two before summing or squaring, without rounding normal inputs."""
    if not values.size:
        return np.float32(0), np.float32(1)
    ordered = np.sort(values)
    if ordered[0] == ordered[-1]:
        return ordered[0], np.float32(1)
    # Sorting makes the reductions independent of the order of context rows.
    _, exponent = np.frexp(max(abs(ordered[0]), abs(ordered[-1])))
    np.ldexp(ordered, -exponent, out=ordered)
    count = np.float32(ordered.size)
    center = np.sum(ordered, dtype=np.float32) / count
    scale = np.sqrt(np.sum(np.square(ordered - center), dtype=np.float32) / count)
    # A rounded mean/std close to 1 could otherwise overflow on restoring units.
    limit = max(abs(ordered[0]), abs(ordered[-1]))
    location = np.ldexp(np.clip(center, -limit, limit), exponent)
    restored = np.ldexp(min(scale, limit), exponent)
    return location, restored if restored > 0 else np.float32(1)


def normalize(
    values: NDArray[np.float32], location: np.float32, scale: np.float32
) -> NDArray[np.float32]:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = values - location
        result = difference / scale
        overflow = ~np.isfinite(difference)
        if overflow.any():
            result[overflow] = values[overflow] / scale - location / scale
    return result


def pack_column(
    values: NDArray[np.float32],
    observed: NDArray[np.bool_],
    context_count: int,
    row_ids: tuple[str, ...],
    name: str,
    kind: str,
    origin: int | float,
    numbers: NDArray[np.float32],
    states: NDArray[np.int64],
) -> dict[str, object]:
    """Use one column of temporary storage, even for wide dense tables."""
    context = observed[:context_count]
    # Source views admit extreme finite numbers. Bound them before fitting so
    # an overflowing conversion cannot contaminate the statistics of other rows.
    # Queries retain their overflow sign until the row-local saturation below.
    np.nan_to_num(values[:context_count], copy=False)
    location, scale = fit(values[:context_count][context])
    x = normalize(values, location, scale)
    clipped = observed & (np.abs(x) > 1e4)
    numbers[:] = np.where(observed, np.clip(x, -1e4, 1e4), 0)
    all_missing = not bool(context.any())
    states[:] = np.where(observed, 2 if all_missing else 0, 1)
    return dict(
        name=name,
        kind=kind,
        origin=origin,
        location=float(location),
        scale=float(scale),
        all_missing=all_missing,
        saturated_rows=[row_ids[int(i)] for i in np.flatnonzero(clipped)],
        saturation=1e4,
    )
