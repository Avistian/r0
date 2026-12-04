"""Bounded CPM community selection on an explicitly authored correlation graph."""

import math
from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.community_partition import partition_graph
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape


@dataclass(frozen=True, slots=True)
class CommunitySelectionPlan:
    method: str = "louvain"
    resolution: float = 0.5
    edge_threshold: float = 0.0
    temperature: float = 0.01
    calibration_rows: int = 64
    max_levels: int = 32
    max_visits: int = 4096
    graph: str = "absolute-pearson"
    objective: str = "cpm"
    representatives: str = "round-robin-internal-degree"
    ties: str = "lowest-original-index"
    categorical: str = "reject-native-codes"
    version: str = "community-selector-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "community-selector-r0-v1"
            or self.method not in ("louvain", "leiden")
            or any(
                type(v) not in (float, int) or not math.isfinite(v)
                for v in (self.resolution, self.edge_threshold, self.temperature)
            )
            or not 0 < self.resolution <= 1
            or not 0 <= self.edge_threshold <= 1
            or not 1e-6 <= self.temperature <= 1
            or type(self.calibration_rows) is not int
            or not 2 <= self.calibration_rows <= 1024
            or type(self.max_levels) is not int
            or not 1 <= self.max_levels <= 64
            or type(self.max_visits) is not int
            or not 1 <= self.max_visits <= 65536
            or self.graph != "absolute-pearson"
            or self.objective != "cpm"
            or self.representatives != "round-robin-internal-degree"
            or self.ties != "lowest-original-index"
            or self.categorical != "reject-native-codes"
        ):
            raise ValueError("invalid explicit community selector settings")


@dataclass(frozen=True, slots=True)
class CommunitySelection:
    indices: tuple[int, ...]
    adjacency: Matrix
    communities: tuple[tuple[int, ...], ...]
    partitions: tuple[tuple[tuple[int, ...], ...], ...]
    refinements: tuple[tuple[tuple[int, ...], ...], ...]
    quality: float
    visits: int
    means: tuple[float, ...]
    scales: tuple[float, ...]


def admit_community_geometry(rows: int, columns: int, plan: CommunitySelectionPlan) -> None:
    if (
        not 1 <= columns <= 128
        or rows * columns * columns > 16777216
        or plan.max_visits * columns * columns > 67108864
    ):
        raise ValueError("community calibration geometry exceeds explicit work bound")


def select_community_columns(
    values: Matrix, count: int, plan: CommunitySelectionPlan, *, seed: int, kinds: tuple[str, ...]
) -> CommunitySelection:
    rows, columns = matrix_shape(values)
    if (
        type(plan) is not CommunitySelectionPlan
        or rows != plan.calibration_rows
        or type(count) is not int
        or not 1 <= count <= columns
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(kinds) is not tuple
        or len(kinds) != columns
    ):
        raise ValueError("community selector requires admitted geometry and identities")
    admit_community_geometry(rows, columns, plan)
    if any(kind != "continuous" for kind in kinds):
        raise ValueError("community similarity requires continuous values, not native codes")
    points = np.asarray(values, dtype=np.float64).T
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        means = points.mean(axis=1)
        centered = points - means[:, None]
        scales = np.sqrt(np.sum(centered**2, axis=1))
        normalized = centered / np.where(scales == 0, 1, scales)[:, None]
        graph = np.abs(normalized @ normalized.T)
    if not all(np.isfinite(v).all() for v in (means, scales, graph)):
        raise ValueError("nonfinite community geometry; no clipping or retry")
    # Correlation roundoff alone can exceed one; keep raw finite weights in custody.
    graph[graph <= plan.edge_threshold] = 0
    np.fill_diagonal(graph, 0)
    communities, partitions, refinements, visits = partition_graph(
        graph,
        method=plan.method,
        resolution=plan.resolution,
        temperature=plan.temperature,
        max_levels=plan.max_levels,
        max_visits=plan.max_visits,
        seed=seed,
    )
    ranked = [sorted(c, key=lambda v: (-float(graph[v, list(c)].sum()), v)) for c in communities]
    selected = tuple(
        v
        for depth in range(max(map(len, ranked)))
        for c in ranked
        if depth < len(c)
        for v in (c[depth],)
    )[:count]
    quality = math.fsum(
        float(graph[np.ix_(c, c)].sum()) / 2 - plan.resolution * len(c) * (len(c) - 1) / 2
        for c in communities
    )
    return CommunitySelection(
        selected,
        frozen_matrix(graph),
        communities,
        partitions,
        refinements,
        quality,
        visits,
        tuple(map(float, means)),
        tuple(map(float, scales)),
    )
