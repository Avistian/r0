"""Finite-pool exponential reweighting with a retained empirical KL calibration."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class EnvironmentWeightPlan:
    method: str = "label"
    pool_rows: int = 256
    target_kl: float = 0.1
    tolerance: float = 1e-8
    max_tau: float = 1e6
    max_iterations: int = 80
    regression_bins: int = 10
    regression_binning: str = "equal-width-pool"
    seed: int = 0
    version: str = "taffy-environment-weights-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "taffy-environment-weights-r0-v1"
            or self.method not in ("label", "covariate", "conditional")
            or type(self.pool_rows) is not int
            or not 16 <= self.pool_rows <= 4096
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (self.target_kl, self.tolerance, self.max_tau)
            )
            or not 0 <= self.target_kl <= 2
            or not 0 < self.tolerance <= 0.001
            or not 1 <= self.max_tau <= 1e12
            or type(self.max_iterations) is not int
            or not 1 <= self.max_iterations <= 128
            or type(self.regression_bins) is not int
            or not 2 <= self.regression_bins <= 100
            or self.regression_binning != "equal-width-pool"
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("invalid explicit environment weight plan")


def _distribution(
    scores: NDArray[np.float64], groups: NDArray[np.int64], tau: float
) -> tuple[NDArray[np.float64], float]:
    weights = np.zeros(len(scores), dtype=np.float64)
    for group in np.unique(groups):
        selected = groups == group
        raw = scores[selected]
        # Subtract before multiplying; exponentials never overflow.
        logits = (raw - raw.max()) * tau
        unnormalized = np.exp(logits)
        weights[selected] = unnormalized / unnormalized.sum() * (len(raw) / len(scores))
    positive = weights > 0
    divergence = float(np.sum(weights[positive] * np.log(len(scores) * weights[positive])))
    return weights, divergence


def calibrate_weights(
    scores: NDArray[np.float64], groups: NDArray[np.int64], plan: EnvironmentWeightPlan
) -> tuple[NDArray[np.float64], float, float, int, float]:
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite environment scores; no retry")
    limit = math.fsum(
        len(scores[groups == g])
        / len(scores)
        * math.log(
            len(scores[groups == g])
            / int(np.count_nonzero(scores[groups == g] == scores[groups == g].max()))
        )
        for g in np.unique(groups)
    )
    if plan.target_kl == 0:
        weights, actual = _distribution(scores, groups, 0.0)
        return weights, 0.0, actual, 0, limit
    if plan.target_kl >= limit:
        raise ValueError("environment KL target unattainable on this pool; no retry")
    lower, upper = 0.0, 1.0
    while True:
        weights, actual = _distribution(scores, groups, upper)
        if actual >= plan.target_kl:
            break
        if upper >= plan.max_tau:
            raise ValueError("environment tau cap reached before KL bracket; no retry")
        upper = min(upper * 2, plan.max_tau)
    for iteration in range(1, plan.max_iterations + 1):
        tau = (lower + upper) / 2
        weights, actual = _distribution(scores, groups, tau)
        if abs(actual - plan.target_kl) <= plan.tolerance:
            return weights, tau, actual, iteration, limit
        if actual < plan.target_kl:
            lower = tau
        else:
            upper = tau
    raise ValueError("environment KL bisection cap reached; no approximate fallback")


def environment_weights(
    inputs: NDArray[np.float64],
    targets: NDArray[np.float64],
    task_type: str,
    plan: EnvironmentWeightPlan,
) -> dict[str, object]:
    rows = len(targets)
    if (
        len(inputs) != rows
        or rows != plan.pool_rows
        or inputs.ndim != 2
        or targets.ndim != 1
        or not 1 <= inputs.shape[1] <= 64
        or rows * inputs.shape[1] > 262144
        or not np.isfinite(inputs).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("environment pool must be finite admitted numeric rows")
    edges: list[float] = []
    if task_type == "regression":
        lo, hi = float(targets.min()), float(targets.max())
        if not math.isfinite(hi - lo):
            raise ValueError("nonfinite regression bin range; no clipping")
        edges = list(map(float, np.linspace(lo, hi, plan.regression_bins + 1)[1:-1]))
        strata = np.searchsorted(edges, targets, side="right").astype(np.int64)
    else:
        strata = targets.astype(np.int64)
    unique = np.unique(strata)
    rng = np.random.default_rng(np.random.SeedSequence([plan.seed, 0x544157]))
    means: list[float] = []
    scales: list[float] = []
    centers: list[list[float]] = []
    class_scores: list[float] = []
    if plan.method == "label":
        class_scores = list(map(float, rng.uniform(0.0, 1.0, len(unique))))
        scores = np.asarray(class_scores, dtype=np.float64)[np.searchsorted(unique, strata)]
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mean = inputs.mean(axis=0)
            scale = inputs.std(axis=0)
            scale[scale == 0] = 1
            standardized = (inputs - mean) / scale
        if not all(np.isfinite(v).all() for v in (mean, scale, standardized)):
            raise ValueError("nonfinite environment standardization; no clipping")
        means, scales = list(map(float, mean)), list(map(float, scale))
        center_count = len(unique) if plan.method == "conditional" else 1
        center_array = rng.uniform(
            standardized.min(axis=0), standardized.max(axis=0), size=(center_count, inputs.shape[1])
        )
        centers = [list(map(float, row)) for row in center_array]
        lookup = (
            np.searchsorted(unique, strata)
            if plan.method == "conditional"
            else np.zeros(rows, dtype=np.int64)
        )
        scores = -np.linalg.norm(standardized - center_array[lookup], axis=1)
    groups = strata if plan.method == "conditional" else np.zeros(rows, dtype=np.int64)
    weights, tau, divergence, iterations, limit = calibrate_weights(scores, groups, plan)
    return {
        "scores": list(map(float, scores)),
        "weights": list(map(float, weights)),
        "strata": list(map(int, strata)),
        "stratum_values": list(map(int, unique)),
        "class_scores": class_scores,
        "centers": centers,
        "means": means,
        "scales": scales,
        "regression_edges": edges,
        "tau": tau,
        "actual_kl": divergence,
        "attainable_kl_limit": limit,
        "iterations": iterations,
        "plan": plan,
    }
