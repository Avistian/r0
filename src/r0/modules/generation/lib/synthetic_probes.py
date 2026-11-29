"""Bounded context-only diagnostics; never a claim of downstream learning benefit."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class SyntheticProbeProtocol:
    max_rows: int = 128
    max_features: int = 32
    max_encoded_features: int = 128
    ridge: float = 1.0
    version: str = "context-probes-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "context-probes-v1"
            or any(
                type(v) is not int or not 4 <= v <= bound
                for v, bound in (
                    (self.max_rows, 512),
                    (self.max_features, 64),
                    (self.max_encoded_features, 256),
                )
            )
            or type(self.ridge) not in (int, float)
            or not np.isfinite(self.ridge)
            or not 0 < self.ridge <= 1e6
        ):
            raise ValueError("invalid bounded synthetic probe protocol")


DEFAULT_PROBE_PROTOCOL = SyntheticProbeProtocol()


def _constant(y: NDArray[np.float64], classification: bool) -> float:
    if classification:
        values, counts = np.unique(y, return_counts=True)
        return float(values[np.argmax(counts)])
    return float(y.mean())


def probe_context(
    task: TrainingTask, protocol: SyntheticProbeProtocol = DEFAULT_PROBE_PROTOCOL
) -> dict[str, Any]:
    """Fit fixed small probes on alternating context rows, score remaining context.

    Query tensors, hidden scores, mechanisms and source metadata are never read.
    Encodings and imputation use only the probe-training half of context.
    """
    if task.inputs.device.type != "cpu" or task.targets.device.type != "cpu":
        raise ValueError("synthetic probes require CPU tensors")
    indices = [
        int(i)
        for i in np.asarray(task.context_indices.detach().cpu().numpy(), dtype=np.int64)[
            : protocol.max_rows
        ]
    ]
    result: dict[str, Any] = {
        "protocol": asdict(protocol),
        "context_rows": indices,
        "status": "unavailable",
        "reason": None,
    }
    if len(indices) < 4 or task.inputs.shape[1] > protocol.max_features:
        return {**result, "reason": "context_too_small_or_feature_limit"}
    x = task.inputs[indices].detach().numpy().astype(np.float64)
    y = task.targets[indices].detach().numpy().astype(np.float64)
    if np.isinf(x).any() or not np.isfinite(y).all() or x.ndim != 2 or y.ndim != 1:
        return {**result, "reason": "nonfinite_or_unsupported_shape"}
    classification = task.task_type != "regression"
    train = np.arange(0, len(indices), 2)
    hold = np.arange(1, len(indices), 2)
    encoded: list[NDArray[np.float64]] = []
    constants = 0
    for j in range(x.shape[1]):
        col = x[:, j]
        observed = col[train][np.isfinite(col[train])]
        constants += int(len(np.unique(observed)) <= 1)
        kind = task.feature_schema[j].kind if task.feature_schema else "continuous"
        if kind in ("categorical", "binary"):
            for value in np.unique(observed):
                encoded.append((col == value).astype(np.float64))
            encoded.append(np.isnan(col).astype(np.float64))
        else:
            filled = np.where(
                np.isnan(col), float(np.median(observed)) if len(observed) else 0.0, col
            )
            scale = max(float(filled[train].std()), 1e-12)
            encoded.append(np.clip((filled - filled[train].mean()) / scale, -1e6, 1e6))
        if len(encoded) > protocol.max_encoded_features:
            return {**result, "reason": "encoded_feature_limit"}
    if not encoded:
        return {**result, "reason": "no_features"}
    z = np.column_stack(encoded)
    if not np.isfinite(z).all() or not np.isfinite(y.var()):
        return {**result, "reason": "nonfinite_derived_statistics"}
    yt = y[train]
    constant = np.full(len(hold), _constant(yt, classification))
    if classification:
        labels = np.unique(yt)
        centers = np.stack([z[train][yt == label].mean(axis=0) for label in labels])
        linear = labels[
            np.argmin(((z[hold, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
        ]
    else:
        centered = yt - yt.mean()
        try:
            beta = np.linalg.solve(
                z[train].T @ z[train] + protocol.ridge * np.eye(z.shape[1]), z[train].T @ centered
            )
        except np.linalg.LinAlgError:
            return {**result, "reason": "linear_solver_failed"}
        linear = z[hold] @ beta + yt.mean()
    best = float("inf")
    stump = constant.copy()
    for j in range(z.shape[1]):
        threshold = float(np.median(z[train, j]))
        left = z[train, j] <= threshold
        if left.all() or not left.any():
            continue
        a, b = _constant(yt[left], classification), _constant(yt[~left], classification)
        fitted = np.asarray(np.where(left, a, b), dtype=np.float64)
        loss = (
            np.count_nonzero(fitted != yt) / len(yt)
            if classification
            else float(np.mean((fitted - yt) ** 2))
        )
        if loss < best:
            best = loss
            stump = np.where(z[hold, j] <= threshold, a, b)
    scale = max(float(yt.var()), 1e-12)
    losses: dict[str, list[float]] = {}
    predictions = {"constant": constant, "linear": linear, "stump": stump}
    for name, values in predictions.items():
        error = values != y[hold] if classification else (values - y[hold]) ** 2
        loss_values = error.astype(np.float64) if classification else error / (scale + error)
        if not np.isfinite(loss_values).all():
            return {**result, "reason": "nonfinite_probe_loss"}
        losses[name] = loss_values.tolist()
    a_loss, b_loss = np.asarray(losses["linear"]), np.asarray(losses["stump"])
    union = float(np.minimum(a_loss, b_loss).mean())
    difficulty = min(float(a_loss.mean()), float(b_loss.mean()))
    complementarity = max(0.0, difficulty - union)
    values, counts = np.unique(y, return_counts=True)
    del values
    return {
        **result,
        "status": "available",
        "reason": None,
        "fit_rows": [indices[int(i)] for i in train],
        "holdout_rows": [indices[int(i)] for i in hold],
        "descriptors": {
            "missing_fraction": float(np.isnan(x).mean()),
            "constant_feature_fraction": constants / x.shape[1],
            "largest_class_share": float(counts.max() / len(y)) if classification else None,
            "target_variance": float(y.var()) if not classification else None,
        },
        "predictions": {name: p.tolist() for name, p in predictions.items()},
        "losses": losses,
        "difficulty_ppm": int(round(difficulty * 1_000_000)),
        "complementarity_ppm": int(round(complementarity * 1_000_000)),
        "union_loss": union,
        "directional_improvement": {
            "linear": float(a_loss.mean()) - union,
            "stump": float(b_loss.mean()) - union,
        },
        "meaning": "context-heldout fixed-probe proxy; downstream benefit NOT_MEASURED",
    }
