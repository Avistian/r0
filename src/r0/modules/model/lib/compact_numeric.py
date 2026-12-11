"""Bulk float-column fitting with the reference's correctly rounded reductions."""

import math

import numpy as np
from numpy.typing import NDArray

from r0.modules.episodes import CompactPredictorView


def pack_float_columns(
    view: CompactPredictorView,
    numbers: NDArray[np.float32],
    states: NDArray[np.int64],
) -> dict[int, dict[str, object]]:
    tags, raw = view.tags, view.values
    float_only = (tags <= 1).all(axis=0)
    indices = [
        j
        for j, f in enumerate(view.features)
        if f.kind in ("continuous", "count", "binary") and bool(float_only[j])
    ]
    if not indices:
        return {}
    all_columns = len(indices) == len(view.features)
    values = raw if all_columns else raw[:, indices]
    observed = (tags if all_columns else tags[:, indices]) == 1
    context = observed[: view.context_count]
    complete = bool(observed.all())
    counts = context.sum(axis=0)
    fitting = (
        values[: view.context_count]
        if complete
        else np.where(context, values[: view.context_count], 0)
    )
    magnitudes = np.max(np.abs(fitting), axis=0)
    scaled = fitting / np.where(magnitudes == 0, 1, magnitudes)
    denominators = np.maximum(counts, 1)
    # np.mean/std would change the reference's rounding. Only arithmetic and
    # sorting are vectorized; each reduction still uses sorted math.fsum.
    centers = (
        np.array([math.fsum(column) for column in np.sort(scaled.T, axis=1).tolist()])
        / denominators
    )
    squares = np.float_power(scaled - centers, 2)
    if not complete:
        squares[~context] = 0
    variances = (
        np.array([math.fsum(column) for column in np.sort(squares.T, axis=1).tolist()])
        / denominators
    )
    locations = centers * magnitudes
    scales = np.array([math.sqrt(v) for v in variances]) * magnitudes
    scales = np.where(scales > 0, scales, 1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        difference = values - locations
        normalized = difference / scales
        overflow = ~np.isfinite(difference)
        if overflow.any():
            np.copyto(normalized, values / scales - locations / scales, where=overflow)
    clipped = observed & (~np.isfinite(normalized) | (np.abs(normalized) > 1e4))
    any_clipped = bool(clipped.any())
    if any_clipped:
        normalized[clipped] = np.copysign(1e4, normalized[clipped])
    if not complete:
        normalized[~observed] = 0
        states[:, indices] = np.where(observed, np.where(counts == 0, 2, 0), 1)
    if all_columns:
        numbers[:] = normalized
    else:
        numbers[:, indices] = normalized
    records: dict[int, dict[str, object]] = {}
    for k, j in enumerate(indices):
        feature = view.features[j]
        records[j] = dict(
            name=feature.name,
            kind=feature.kind,
            origin=0,
            location=float(locations[k]),
            scale=float(scales[k]),
            all_missing=bool(counts[k] == 0),
            saturated_rows=[
                view.row_ids[int(i)] for i in (np.flatnonzero(clipped[:, k]) if any_clipped else ())
            ],
            saturation=1e4,
        )
    return records
