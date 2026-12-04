"""Explicit r0 column-diversity adaptations of Mitra-v2 section 2.3 selectors."""

from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.community_selector import (
    CommunitySelection,
    CommunitySelectionPlan,
    select_community_columns,
)
from r0.modules.priors.lib.entropy_selector import (
    EntropySelection,
    EntropySelectionPlan,
    select_entropy_columns,
)
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape


@dataclass(frozen=True, slots=True)
class DiversitySelectionPlan:
    method: str = "farthest-point"
    scaling: str = "standardize"
    initialization: str = "seeded-first-farthest"
    max_iterations: int = 32
    calibration_rows: int = 64
    distance: str = "squared-euclidean"
    ties: str = "lowest-original-index"
    empty_cluster: str = "retain-center"
    categorical: str = "reject-native-codes"
    version: str = "mitra-diversity-selector-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "mitra-diversity-selector-r0-v1"
            or self.method not in ("farthest-point", "kmeans")
            or self.scaling not in ("raw", "standardize")
            or self.initialization
            not in ("lowest-first-farthest", "seeded-first-farthest", "seeded-distinct")
            or self.distance != "squared-euclidean"
            or self.ties != "lowest-original-index"
            or self.empty_cluster != "retain-center"
            or self.categorical != "reject-native-codes"
            or type(self.max_iterations) is not int
            or not 1 <= self.max_iterations <= 128
            or type(self.calibration_rows) is not int
            or not 2 <= self.calibration_rows <= 1024
        ):
            raise ValueError("invalid explicit diversity selector settings")


@dataclass(frozen=True, slots=True)
class DiversitySelection:
    indices: tuple[int, ...]
    centers: Matrix
    iterations: int
    initial_indices: tuple[int, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]


def _distance(points: NDArray[np.float64], center: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.sum((points - center) ** 2, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite diversity distances; no clipping or retry")
    return result


def _farthest(points: NDArray[np.float64], count: int, first: int) -> tuple[int, ...]:
    selected = [first]
    minimum = _distance(points, points[first])
    while len(selected) < count:
        minimum[selected] = -1
        index = int(np.argmax(minimum))
        selected.append(index)
        minimum = np.minimum(minimum, _distance(points, points[index]))
    return tuple(selected)


@overload
def select_diverse_columns(
    values: Matrix, count: int, plan: CommunitySelectionPlan, *, seed: int, kinds: tuple[str, ...]
) -> CommunitySelection: ...


@overload
def select_diverse_columns(
    values: Matrix, count: int, plan: DiversitySelectionPlan, *, seed: int, kinds: tuple[str, ...]
) -> DiversitySelection: ...


@overload
def select_diverse_columns(
    values: Matrix, count: int, plan: EntropySelectionPlan, *, seed: int, kinds: tuple[str, ...]
) -> EntropySelection: ...


def select_diverse_columns(
    values: Matrix,
    count: int,
    plan: DiversitySelectionPlan | EntropySelectionPlan | CommunitySelectionPlan,
    *,
    seed: int,
    kinds: tuple[str, ...],
) -> DiversitySelection | EntropySelection | CommunitySelection:
    if type(plan) is CommunitySelectionPlan:
        return select_community_columns(values, count, plan, seed=seed, kinds=kinds)
    if type(plan) is EntropySelectionPlan:
        return select_entropy_columns(values, count, plan, seed=seed, kinds=kinds)
    rows, columns = matrix_shape(values)
    if (
        type(plan) is not DiversitySelectionPlan
        or rows != plan.calibration_rows
        or type(count) is not int
        or not 1 <= count <= columns <= 1024
        or rows * columns > 262144
        or rows * columns * count > 16777216
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(kinds) is not tuple
        or len(kinds) != columns
    ):
        raise ValueError("diversity selector exceeds admitted geometry or identities")
    if any(kind != "continuous" for kind in kinds):
        raise ValueError(
            "diversity distances require continuous representations, not native categorical codes"
        )
    points = np.asarray(values, dtype=np.float64).T.copy()
    means = points.mean(axis=1) if plan.scaling == "standardize" else np.zeros(columns)
    scales = points.std(axis=1) if plan.scaling == "standardize" else np.ones(columns)
    scales[scales == 0] = 1
    points = (points - means[:, None]) / scales[:, None]
    if not np.isfinite(points).all():
        raise ValueError("nonfinite diversity scaling; no clipping or retry")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x444956]))
    first = 0 if plan.initialization == "lowest-first-farthest" else int(rng.integers(columns))
    initial = (
        tuple(map(int, rng.permutation(columns)[:count]))
        if plan.initialization == "seeded-distinct"
        else _farthest(points, count, first)
    )
    centers = points[list(initial)].copy()
    iterations = 0
    if plan.method == "kmeans":
        for iteration in range(plan.max_iterations):
            # Pairwise distances retain O(columns * count) storage; avoid a
            # columns * count * rows temporary and its hidden workspace cost.
            distances = np.stack([_distance(points, center) for center in centers], axis=1)
            if not np.isfinite(distances).all():
                raise ValueError("nonfinite diversity distances; no clipping or retry")
            assignments = np.argmin(distances, axis=1)
            updated = centers.copy()
            for cluster in range(count):
                members = points[assignments == cluster]
                if len(members):
                    updated[cluster] = members.mean(axis=0)
            iterations = iteration + 1
            same = np.array_equal(updated, centers)
            centers = updated
            if same:
                break
        chosen: list[int] = []
        for center in centers:
            distance = _distance(points, center)
            distance[chosen] = np.inf
            chosen.append(int(np.argmin(distance)))
        selected = tuple(chosen)
    else:
        # Seeded-distinct selects only the initial anchor for farthest traversal.
        selected = _farthest(points, count, initial[0])
        centers = points[list(selected)]
    if not np.isfinite(centers).all():
        raise ValueError("nonfinite diversity centers; no clipping or retry")
    return DiversitySelection(
        selected,
        frozen_matrix(centers),
        iterations,
        initial,
        tuple(map(float, means)),
        tuple(map(float, scales)),
    )
