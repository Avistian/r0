"""Explicit one-dimensional nearest-neighbour entropy ranking; no source defaults."""

import math
from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape


@dataclass(frozen=True, slots=True)
class EntropySelectionPlan:
    neighbors: int = 3
    scaling: str = "raw"
    calibration_rows: int = 64
    distance: str = "absolute-scalar"
    ties: str = "lowest-original-index"
    zero_radius: str = "undefined-rank-last"
    categorical: str = "reject-native-codes"
    version: str = "knn-entropy-selector-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "knn-entropy-selector-r0-v1"
            or type(self.calibration_rows) is not int
            or not 2 <= self.calibration_rows <= 1024
            or type(self.neighbors) is not int
            or not 1 <= self.neighbors < self.calibration_rows
            or self.scaling not in ("raw", "standardize")
            or self.distance != "absolute-scalar"
            or self.ties != "lowest-original-index"
            or self.zero_radius != "undefined-rank-last"
            or self.categorical != "reject-native-codes"
        ):
            raise ValueError("invalid explicit entropy selector settings")


@dataclass(frozen=True, slots=True)
class EntropySelection:
    indices: tuple[int, ...]
    entropies: tuple[float | None, ...]
    zero_radius_counts: tuple[int, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]


def admit_entropy_geometry(rows: int, columns: int) -> None:
    if not 1 <= columns <= 1024 or rows * columns > 262144 or rows * rows * columns > 16777216:
        raise ValueError("entropy calibration geometry exceeds explicit work bound")


def select_entropy_columns(
    values: Matrix, count: int, plan: EntropySelectionPlan, *, seed: int, kinds: tuple[str, ...]
) -> EntropySelection:
    rows, columns = matrix_shape(values)
    if (
        type(plan) is not EntropySelectionPlan
        or rows != plan.calibration_rows
        or type(count) is not int
        or not 1 <= count <= columns
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(kinds) is not tuple
        or len(kinds) != columns
    ):
        raise ValueError("entropy selector requires admitted geometry and identities")
    admit_entropy_geometry(rows, columns)
    if any(kind != "continuous" for kind in kinds):
        raise ValueError("entropy ranking requires continuous values, not native categorical codes")
    points = np.asarray(values, dtype=np.float64).T.copy()
    means = points.mean(axis=1) if plan.scaling == "standardize" else np.zeros(columns)
    scales = points.std(axis=1) if plan.scaling == "standardize" else np.ones(columns)
    scales[scales == 0] = 1
    points = (points - means[:, None]) / scales[:, None]
    if (
        not np.isfinite(points).all()
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
    ):
        raise ValueError("nonfinite entropy scaling; no clipping or retry")
    # psi(n)-psi(k) is an exact finite harmonic difference for integer arguments.
    offset = math.fsum(1 / i for i in range(plan.neighbors, rows)) + math.log(2)
    entropies: list[float | None] = []
    zero_counts: list[int] = []
    for column in points:
        # Only one rows-by-rows matrix is live; diagonal is excluded explicitly.
        with np.errstate(over="ignore", invalid="ignore"):
            distances = np.abs(column[:, None] - column[None, :])
        if not np.isfinite(distances).all():
            raise ValueError("nonfinite entropy distances; no clipping or retry")
        np.fill_diagonal(distances, np.inf)
        distances.partition(plan.neighbors - 1, axis=1)
        radii = distances[:, plan.neighbors - 1]
        zero_counts.append(int(np.count_nonzero(radii == 0)))
        value = None if zero_counts[-1] else offset + math.fsum(map(math.log, radii)) / rows
        if value is not None and not math.isfinite(value):
            raise ValueError("nonfinite entropy estimate; no clipping or retry")
        entropies.append(value)
    indices = sorted(
        range(columns),
        key=lambda i: (entropies[i] is None, -(entropies[i] or 0.0), i),
    )[:count]
    return EntropySelection(
        tuple(indices),
        tuple(entropies),
        tuple(zero_counts),
        tuple(map(float, means)),
        tuple(map(float, scales)),
    )
