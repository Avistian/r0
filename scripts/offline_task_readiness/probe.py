"""Fixed offline baselines; no query values, hidden mechanisms or task selection."""

import warnings

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def encode(x, train, hold, schema):
    categorical = [i for i, f in enumerate(schema) if f.kind in ("binary", "categorical")]
    numeric = [i for i in range(x.shape[1]) if i not in categorical]
    estimated = 2 * len(numeric) + sum(
        len(np.unique(x[train, j][np.isfinite(x[train, j])])) + 1 for j in categorical
    )
    if estimated > 256:
        raise ValueError("encoded feature bound exceeds 256")
    parts = []
    if numeric:
        parts.append(
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    StandardScaler(),
                ),
                numeric,
            )
        )
    if categorical:
        parts.append(
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categorical,
            )
        )
    transformer = ColumnTransformer(parts)
    fitted = transformer.fit_transform(x[train])
    held = transformer.transform(x[hold])
    if fitted.shape[1] > 256 or not np.isfinite(fitted).all() or not np.isfinite(held).all():
        raise ValueError("nonfinite or excessive encoded features")
    return fitted, held


def score_regression(target, prediction):
    if np.all(target == target[0]):
        return {"r2": None, "r2_reason": "constant_holdout"}
    magnitude = max(float(np.max(np.abs(target))), float(np.max(np.abs(prediction))), 1.0)
    target, prediction = target / magnitude, prediction / magnitude
    variance = float(np.sum((target - target.mean()) ** 2))
    if variance == 0:
        return {"r2": None, "r2_reason": "zero_or_underflowed_holdout_variance"}
    value = 1.0 - float(np.sum((prediction - target) ** 2)) / variance
    return {
        "r2": value if np.isfinite(value) else None,
        "r2_reason": None if np.isfinite(value) else "nonfinite_score",
    }


def fit_models(train_x, train_y, held_x, held_y, task_type, classes, seed):
    regression = task_type == "regression"
    common = dict(
        n_estimators=32,
        num_leaves=15,
        max_depth=6,
        max_bin=63,
        learning_rate=0.1,
        n_jobs=1,
        random_state=seed,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    models = {
        "linear": Ridge(alpha=1.0) if regression else LogisticRegression(C=1.0, max_iter=200),
        "lightgbm": lgb.LGBMRegressor(**common) if regression else lgb.LGBMClassifier(**common),
    }
    reports = {}
    for name, model in models.items():
        report = {"status": "unavailable", "reason": None, "parameters": model.get_params()}
        reports[name] = report
        if not regression and len(np.unique(train_y)) < 2:
            report["reason"] = "single_class_training_fold"
            continue
        try:
            with (
                warnings.catch_warnings(record=True) as caught,
                np.errstate(over="raise", invalid="raise"),
            ):
                warnings.simplefilter("always")
                model.fit(train_x, train_y)
                prediction = np.asarray(model.predict(held_x), dtype=np.float64)
                if not np.isfinite(prediction).all():
                    raise ValueError("nonfinite predictions")
                report.update(
                    status="available",
                    predictions=prediction.tolist(),
                    warnings=[str(item.message) for item in caught],
                )
                if regression:
                    report.update(score_regression(held_y, prediction))
                else:
                    probabilities = np.zeros((len(held_y), len(classes)))
                    probabilities[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(
                        held_x
                    )
                    if not np.isfinite(probabilities).all():
                        raise ValueError("nonfinite probabilities")
                    report.update(
                        probabilities=probabilities.tolist(),
                        class_order=list(range(len(classes))),
                        fit_classes=np.asarray(model.classes_, dtype=int).tolist(),
                        holdout_classes=np.unique(held_y).astype(int).tolist(),
                        accuracy=float(np.mean(prediction == held_y)),
                        auroc=None,
                        auroc_reason=None,
                    )
                    if task_type == "binary" and len(np.unique(held_y)) == 2:
                        report["auroc"] = float(roc_auc_score(held_y, probabilities[:, 1]))
                    elif task_type == "multiclass" and len(np.unique(held_y)) == len(classes):
                        report["auroc"] = float(
                            roc_auc_score(
                                held_y,
                                probabilities,
                                labels=np.arange(len(classes)),
                                multi_class="ovr",
                                average="macro",
                            )
                        )
                    else:
                        report["auroc_reason"] = "missing_holdout_classes"
            report["warnings"] = [str(item.message) for item in caught]
        except Exception as error:
            report.update(status="failed", reason=f"{type(error).__name__}: {error}")
    return reports


def measure(task, train_rows=128, holdout_rows=64, seed=0):
    if task.inputs.device.type != "cpu" or task.targets.device.type != "cpu":
        raise ValueError("offline baseline requires CPU tensors")
    context = task.context_indices[:512].numpy()
    queries = task.query_indices.numpy()
    if (
        context.dtype.kind not in "iu"
        or len(set(context.tolist())) != len(context)
        or np.any(context < 0)
        or np.any(context >= len(task.inputs))
        or np.isin(context, queries).any()
    ):
        raise ValueError("invalid or overlapping context/query identities")
    if len(context) < train_rows + holdout_rows or not 1 <= task.inputs.shape[1] <= 32:
        raise ValueError("insufficient context or feature limit")
    x = task.inputs[context].numpy().astype(np.float64)
    y = task.targets[context].numpy().astype(np.float64)
    if x.ndim != 2 or y.ndim != 1 or np.isinf(x).any() or not np.isfinite(y).all():
        raise ValueError("unsupported or nonfinite context")
    if task.task_type not in ("regression", "binary", "multiclass"):
        raise ValueError("unsupported task type")
    if task.task_type != "regression" and (
        not 2 <= len(task.classes) <= 100
        or np.any(y != np.floor(y))
        or np.any(y < 0)
        or np.any(y >= len(task.classes))
    ):
        raise ValueError("invalid class vocabulary")
    order = np.random.default_rng(seed).permutation(len(context))
    train, hold = order[:train_rows], order[train_rows : train_rows + holdout_rows]
    fitted, held = encode(x, train, hold, task.feature_schema)
    models = fit_models(fitted, y[train], held, y[hold], task.task_type, task.classes, seed)
    return {
        "protocol": "offline-lightgbm-linear-context-v1",
        "task_type": task.task_type,
        "context_rows": context.tolist(),
        "context_rows_omitted": len(task.context_indices) - len(context),
        "fit_rows": context[train].tolist(),
        "holdout_rows": context[hold].tolist(),
        "holdout_targets": y[hold].tolist(),
        "models": models,
        "descriptors": {
            "missing_fraction": float(np.isnan(x).mean()),
            "categorical_share": sum(
                f.kind in ("categorical", "binary") for f in task.feature_schema
            )
            / x.shape[1]
            if task.feature_schema
            else None,
            "schema_declared": bool(task.feature_schema),
            "largest_class_share": float(np.unique(y, return_counts=True)[1].max() / len(y))
            if task.task_type != "regression"
            else None,
        },
        "native_generator_correctness": "NOT_ASSESSED",
        "selection_applied": False,
        "downstream_benefit": "NOT_MEASURED",
    }
