"""Stable location and population scale for already-validated support values."""

import math

import numpy as np
from numpy.typing import NDArray


def support_location_scale(
    sample: NDArray[np.float64], scale_floor: float
) -> tuple[float, float, float]:
    magnitude = float(np.max(np.abs(sample)))
    normalized = sample / magnitude if magnitude else sample
    center = float(np.mean(normalized))
    mean = magnitude * center
    std = magnitude * float(np.sqrt(np.mean((normalized - center) ** 2)))
    scale = max(std, scale_floor)
    if not all(math.isfinite(v) for v in (mean, std, scale)):
        raise ValueError("support moment fit is nonfinite")
    return mean, std, scale
