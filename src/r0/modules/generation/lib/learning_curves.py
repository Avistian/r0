"""Repeated context holdouts with nested training sizes and bounded learner capacity."""

import importlib
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class LearningCurveProtocol:
    train_sizes: tuple[int, ...] = (8, 16, 32, 64)
    validation_rows: int = 32
    repeats: int = 3
    max_rows: int = 512
    max_features: int = 32
    max_encoded_features: int = 128
    forest_trees: int = 32
    forest_depth: int = 6
    ridge: float = 1.0
    seed: int = 0
    version: str = "context-learning-curve-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "context-learning-curve-v1"
            or type(self.train_sizes) is not tuple
            or not 1 <= len(self.train_sizes) <= 8
            or any(type(n) is not int or not 2 <= n <= 480 for n in self.train_sizes)
            or tuple(sorted(set(self.train_sizes))) != self.train_sizes
            or any(
                type(v) is not int or not lo <= v <= hi
                for v, lo, hi in (
                    (self.validation_rows, 2, 256),
                    (self.repeats, 1, 5),
                    (self.max_rows, 4, 512),
                    (self.max_features, 1, 64),
                    (self.max_encoded_features, 1, 256),
                    (self.forest_trees, 1, 64),
                    (self.forest_depth, 1, 12),
                    (self.seed, 0, 2**32 - 1),
                )
            )
            or self.train_sizes[-1] + self.validation_rows > self.max_rows
            or type(self.ridge) not in (int, float)
            or not np.isfinite(self.ridge)
            or not 0 < self.ridge <= 1e6
        ):
            raise ValueError("invalid bounded learning-curve protocol")


def _encode(
    x: NDArray[np.float64], fit: NDArray[np.int64], kinds: tuple[str, ...], limit: int
) -> NDArray[np.float64] | None:
    columns: list[NDArray[np.float64]] = []
    for j, kind in enumerate(kinds):
        col = x[:, j]
        observed = col[fit][np.isfinite(col[fit])]
        if kind in ("binary", "categorical"):
            values = np.unique(observed)
            if len(columns) + len(values) + 1 > limit:
                return None
            columns.extend((col == value).astype(np.float64) for value in values)
            columns.append(np.isnan(col).astype(np.float64))
        else:
            # Scale before centering to keep finite extreme inputs from overflowing.
            magnitude = max(float(np.max(np.abs(observed))) if len(observed) else 0, 1.0)
            scaled = np.clip(col / magnitude, -1e6, 1e6)
            median = float(np.median(scaled[fit][np.isfinite(scaled[fit])])) if len(observed) else 0
            filled = np.where(np.isnan(scaled), median, scaled)
            scale = max(float(filled[fit].std()), 1e-12)
            columns.append(np.clip((filled - filled[fit].mean()) / scale, -1e6, 1e6))
        if len(columns) > limit:
            return None
    return np.column_stack(columns)


def _regression_predictions(
    z: NDArray[np.float64],
    y: NDArray[np.float64],
    fit: NDArray[np.int64],
    hold: NDArray[np.int64],
    protocol: LearningCurveProtocol,
    seed: int,
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64], dict[str, float]]:
    magnitude = max(float(np.max(np.abs(y[fit]))), 1.0)
    normalized = y[fit] / magnitude
    mean = float(normalized.mean())
    scale = max(float(normalized.std()), 1e-12)
    target = (normalized - mean) / scale
    center = z[fit].mean(axis=0)
    design = z[fit] - center
    beta: NDArray[np.float64] = np.linalg.solve(
        design.T @ design + protocol.ridge * np.eye(z.shape[1]), design.T @ target
    )
    backend: Any = importlib.import_module("sklearn.ensemble")
    forest = backend.RandomForestRegressor(
        n_estimators=protocol.forest_trees,
        max_depth=protocol.forest_depth,
        random_state=seed,
        n_jobs=1,
    ).fit(z[fit], target)
    predictions = {
        "constant": np.zeros(len(hold)),
        "linear": (z[hold] - center) @ beta,
        "forest": np.asarray(forest.predict(z[hold]), dtype=np.float64),
    }
    raw = {name: (pred * scale + mean) * magnitude for name, pred in predictions.items()}
    return raw, y[hold], {"magnitude": magnitude, "mean": mean, "scale": scale}


def _classification_predictions(
    z: NDArray[np.float64],
    y: NDArray[np.float64],
    fit: NDArray[np.int64],
    hold: NDArray[np.int64],
    protocol: LearningCurveProtocol,
    seed: int,
) -> dict[str, NDArray[np.float64]]:
    labels, counts = np.unique(y[fit], return_counts=True)
    constant = np.full(len(hold), labels[np.argmax(counts)])
    center = z[fit].mean(axis=0)
    design = z[fit] - center
    target = np.asarray(y[fit, None] == labels[None, :], dtype=np.float64)
    intercept = target.mean(axis=0)
    beta: NDArray[np.float64] = np.linalg.solve(
        design.T @ design + protocol.ridge * np.eye(z.shape[1]),
        design.T @ (target - intercept),
    )
    backend: Any = importlib.import_module("sklearn.ensemble")
    forest = backend.RandomForestClassifier(
        n_estimators=protocol.forest_trees,
        max_depth=protocol.forest_depth,
        random_state=seed,
        n_jobs=1,
    ).fit(z[fit], y[fit])
    return {
        "constant": constant,
        "linear": labels[np.argmax((z[hold] - center) @ beta + intercept, axis=1)],
        "forest": np.asarray(forest.predict(z[hold]), dtype=np.float64),
    }


def probe_learning_curve(
    task: TrainingTask, protocol: LearningCurveProtocol = LearningCurveProtocol()
) -> dict[str, Any]:
    """Measure fixed learners using only context observations and labels.

    This does not select tasks or establish downstream usefulness. Regression
    predictions are in original target units. Only the first
    max_rows context rows are inspected; requested sizes are never silently resized.
    """
    if any(t.device.type != "cpu" for t in (task.inputs, task.targets, task.context_indices)):
        raise ValueError("learning curves require CPU tensors")
    report: dict[str, Any] = {
        "protocol": asdict(protocol),
        "status": "unavailable",
        "reason": None,
        "backend_versions": {name: version(name) for name in ("numpy", "scikit-learn")},
        "downstream_benefit": "NOT_MEASURED",
        "selection_applied": False,
        "folds": [],
        "summary": {},
    }
    if task.inputs.ndim != 2 or task.targets.ndim != 1 or task.context_indices.ndim != 1:
        return {**report, "reason": "unsupported_shape"}
    indices = task.context_indices[: protocol.max_rows].detach().numpy()
    if (
        indices.dtype.kind not in "iu"
        or len(set(indices.tolist())) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(task.inputs))
        or len(task.targets) != len(task.inputs)
    ):
        return {**report, "reason": "invalid_context_indices"}
    report["context_rows"] = indices.tolist()
    report["context_rows_omitted"] = len(task.context_indices) - len(indices)
    # Inspect identities, never query features or labels. Bound metadata work too.
    queries = task.query_indices
    if queries.device.type != "cpu" or queries.ndim != 1 or queries.numel() > 1_000_000:
        return {**report, "reason": "unsupported_query_index_metadata"}
    query_indices = queries.detach().numpy()
    if query_indices.dtype.kind not in "iu":
        return {**report, "reason": "invalid_query_indices"}
    if np.isin(query_indices, indices).any():
        return {**report, "reason": "overlapping_context_query"}
    if not 1 <= task.inputs.shape[1] <= protocol.max_features:
        return {**report, "reason": "feature_limit"}
    sizes = [n for n in protocol.train_sizes if n + protocol.validation_rows <= len(indices)]
    report["unavailable_train_sizes"] = [n for n in protocol.train_sizes if n not in sizes]
    if not sizes:
        return {**report, "reason": "insufficient_context"}
    x = task.inputs[indices].detach().numpy().astype(np.float64)
    y = task.targets[indices].detach().numpy().astype(np.float64)
    if np.isinf(x).any() or not np.isfinite(y).all():
        return {**report, "reason": "nonfinite_context"}
    if task.task_type not in ("regression", "binary", "multiclass"):
        return {**report, "reason": "unsupported_task_type"}
    classification = task.task_type != "regression"
    if classification and (
        not task.classes
        or len(task.classes) > 64
        or np.any(y != np.floor(y))
        or np.any(y < 0)
        or np.any(y >= len(task.classes))
    ):
        return {**report, "reason": "invalid_or_excessive_class_vocabulary"}
    kinds = tuple(f.kind for f in task.feature_schema) or ("continuous",) * x.shape[1]
    for repeat in range(protocol.repeats):
        seed = (protocol.seed + repeat) % 2**32
        order = np.random.default_rng(seed).permutation(len(indices))
        hold = order[: protocol.validation_rows]
        for size in sizes:
            fit = order[protocol.validation_rows : protocol.validation_rows + size]
            fold: dict[str, Any] = {
                "repeat": repeat,
                "train_size": size,
                "fit_rows": indices[fit].tolist(),
                "holdout_rows": indices[hold].tolist(),
                "status": "unavailable",
                "reason": None,
            }
            report["folds"].append(fold)
            z = _encode(x, fit, kinds, protocol.max_encoded_features)
            if z is None:
                fold["reason"] = "encoded_feature_limit"
                continue
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    if classification:
                        predictions = _classification_predictions(z, y, fit, hold, protocol, seed)
                        target, transform, scoring_scale = y[hold], None, None
                        losses = {
                            name: (pred != target).astype(np.float64)
                            for name, pred in predictions.items()
                        }
                    else:
                        predictions, target, transform = _regression_predictions(
                            z, y, fit, hold, protocol, seed
                        )
                        # Scoring only: fixed for all sizes sharing this holdout.
                        # This statistic is never supplied to a learner or encoder.
                        magnitude = max(float(np.max(np.abs(target))), 1.0)
                        scale = max(float((target / magnitude).std()), 1e-12)
                        scoring_scale = {"magnitude": magnitude, "std": scale}
                        residuals = {
                            name: (pred / magnitude - target / magnitude) / scale
                            for name, pred in predictions.items()
                        }
                        losses = {
                            name: np.square(np.abs(error) / np.hypot(1, error))
                            for name, error in residuals.items()
                        }
                    if any(
                        not np.isfinite(v).all() for v in (*predictions.values(), *losses.values())
                    ):
                        raise FloatingPointError("nonfinite probe output")
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                fold["reason"] = "nonfinite_or_failed_fit"
                continue
            fold.update(
                {
                    "status": "available",
                    "target_transform": transform,
                    "scoring_scale": scoring_scale,
                    "holdout_targets": target.tolist(),
                    "predictions": {k: v.tolist() for k, v in predictions.items()},
                    "losses": {k: v.tolist() for k, v in losses.items()},
                    "mean_loss": {k: float(v.mean()) for k, v in losses.items()},
                }
            )
            if classification:
                present = np.unique(target)
                fold["class_coverage"] = {
                    "fit": np.unique(y[fit]).astype(int).tolist(),
                    "holdout": present.astype(int).tolist(),
                    "absent_from_holdout": sorted(set(range(len(task.classes))) - set(present)),
                    "single_class_fit": len(np.unique(y[fit])) == 1,
                }
                fold["balanced_error"] = {
                    k: float(np.mean([v[target == label].mean() for label in present]))
                    for k, v in losses.items()
                }
    for size in sizes:
        available = [
            f for f in report["folds"] if f["train_size"] == size and f["status"] == "available"
        ]
        report["summary"][str(size)] = (
            {
                name: {
                    "mean_loss": float(np.mean([f["mean_loss"][name] for f in available])),
                    "repeat_losses": [f["mean_loss"][name] for f in available],
                    "available_repeats": len(available),
                    "requested_repeats": protocol.repeats,
                    "mean_balanced_error": float(
                        np.mean([f["balanced_error"][name] for f in available])
                    )
                    if classification
                    else None,
                }
                for name in ("constant", "linear", "forest")
            }
            if available
            else {}
        )
    count = sum(f["status"] == "available" for f in report["folds"])
    report["status"] = (
        "available"
        if count == len(report["folds"]) and not report["unavailable_train_sizes"]
        else "partial"
        if count
        else "unavailable"
    )
    report["reason"] = None if report["status"] == "available" else "some_or_all_folds_unavailable"
    report["loss_definition"] = (
        "classification error; balanced error averages only holdout-present classes"
        if classification
        else "squared_error / (holdout_variance_floor + squared_error)"
    )
    return report
