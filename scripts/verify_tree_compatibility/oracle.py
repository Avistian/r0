"""Refit native backends independently and compare exported predictions on boundaries."""

import importlib
import json
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch
from sklearn import ensemble, tree

from r0.modules import priors as p


def probes(function):
    rows = [[-4.0, -1.0], [-1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [4.0, 4.0]]
    tables = (
        function.trees
        if isinstance(function, p.FrozenXGBoostVector)
        else tuple(table for output in function.outputs for table in output.trees)
    )
    for table in tables:
        for feature, threshold in zip(table.features, table.thresholds, strict=True):
            if feature < 0:
                continue
            rounded = np.float32(threshold)
            for value in (
                threshold,
                np.nextafter(threshold, -np.inf),
                np.nextafter(threshold, np.inf),
                float(np.nextafter(rounded, np.float32(-np.inf))),
                float(np.nextafter(rounded, np.float32(np.inf))),
            ):
                row = [0.0, 0.0]
                row[feature] = float(value)
                rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def compare(fit):
    x = probes(fit.function)
    started = time.perf_counter()
    emitted = p.evaluate_frozen_function(fit.function, torch.tensor(x)).numpy()
    evaluation_seconds = time.perf_counter() - started
    model_inputs, model_targets = np.asarray(fit.inputs), np.asarray(fit.targets)
    probability_errors = []
    if isinstance(fit.function, p.FrozenXGBoostVector):
        backend = importlib.import_module("xgboost")
        model = backend.train(
            json.loads(fit.backend_parameters[0]),
            backend.DMatrix(model_inputs, label=model_targets),
            num_boost_round=fit.plan.estimators,
        )
        expected = np.asarray(model.predict(backend.DMatrix(x))).reshape(emitted.shape)
        model_matches = bytes(model.save_raw(raw_format="json")).decode("ascii") == fit.model_json
        tolerance = 2e-6
    else:
        names = {
            "dt": "DecisionTree",
            "extra_trees": "ExtraTrees",
            "rf": "RandomForest",
            "gbdt": "GradientBoosting",
        }
        classification = fit.plan.task == "classification"
        constructor = getattr(
            tree if fit.plan.family == "dt" else ensemble,
            names[fit.plan.family] + ("Classifier" if classification else "Regressor"),
        )
        expected = []
        actual_scores = p.inspect_fitted_tree_scores(fit.function, torch.tensor(x))
        for channel, parameters in enumerate(fit.backend_parameters):
            model = constructor(**json.loads(parameters)).fit(
                model_inputs, model_targets[:, channel]
            )
            expected.append(model.predict(x))
            if classification:
                probability_errors.append(
                    float(np.max(np.abs(actual_scores[channel].numpy() - model.predict_proba(x))))
                )
        expected = np.stack(expected, axis=1)
        model_matches, tolerance = None, 1e-12
    error = float(np.max(np.abs(expected - emitted)))
    permuted = p.evaluate_frozen_function(fit.function, torch.tensor(x[::-1].copy())).numpy()
    chunked = np.concatenate(
        [
            p.evaluate_frozen_function(fit.function, torch.tensor(part)).numpy()
            for part in np.array_split(x, 3)
        ]
    )
    passed = (
        error <= tolerance
        and all(e <= tolerance for e in probability_errors)
        and model_matches is not False
        and np.array_equal(permuted, emitted[::-1])
        and np.array_equal(chunked, emitted)
    )
    return {
        "passed": passed,
        "frozen_evaluation_seconds": evaluation_seconds,
        "max_prediction_error": error,
        "max_probability_error": max(probability_errors, default=0.0),
        "tolerance": tolerance,
        "native_model_matches": model_matches,
        "probes": x.tolist(),
        "expected": expected.tolist(),
        "observed": emitted.tolist(),
    }


@contextmanager
def fitting_disabled():
    """Saved replay must succeed even when every fitting entrypoint raises."""
    with ExitStack() as stack:
        for module, name in (
            (tree, "DecisionTree"),
            (ensemble, "ExtraTrees"),
            (ensemble, "RandomForest"),
            (ensemble, "GradientBoosting"),
        ):
            for suffix in ("Classifier", "Regressor"):
                stack.enter_context(
                    patch.object(
                        getattr(module, name + suffix),
                        "fit",
                        side_effect=AssertionError("saved replay attempted backend fitting"),
                    )
                )
        stack.enter_context(
            patch.object(
                importlib.import_module("xgboost"),
                "train",
                side_effect=AssertionError("saved replay attempted XGBoost fitting"),
            )
        )
        yield
