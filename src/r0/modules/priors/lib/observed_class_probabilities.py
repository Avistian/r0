"""Bounded observed-input class laws; never promote an arbitrary source conditional."""

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.observation_sequence import (
    ColumnProjectionObservationStage,
    MeasurementObservationStage,
    ObservationSequence,
)
from r0.modules.priors.lib.observed_native_probabilities import native_observed_probabilities
from r0.modules.priors.lib.training_task import TrainingTask


def observed_class_probabilities(
    task: TrainingTask,
    source: TrainingTask,
    sequence: ObservationSequence,
    indices: Sequence[int],
    *,
    limits: CausalLimits,
) -> dict[str, Any]:
    """Called only after inspection validates original source and observation custody."""
    report: dict[str, Any] = {
        "version": "observed-class-probabilities-v1",
        "status": "UNAVAILABLE",
        "conditioning": "frozen source mechanism and retained observation controls",
        "row_indices": list(indices),
        "classes": list(task.classes),
        "probabilities": None,
        "reason": None,
        "bayesian_parameter_posterior": False,
        "numerics": "float64 evaluation of the ideal affine law; not quantization-aware inference",
    }

    def unavailable(reason: str) -> dict[str, Any]:
        return {**report, "reason": reason}

    recipe = json.loads(source.recipe_json)["recipe"]
    if "quality_retry" in json.loads(task.recipe_json):
        return unavailable("quality-selection-conditioning-not-established")
    if recipe.get("version") not in ("linear-v1", "native-causal-v1") or task.task_type not in (
        "binary",
        "multiclass",
    ):
        return unavailable("unsupported-source-class-law")
    width = source.inputs.shape[1]
    mapping = list(range(width))
    scales = np.ones(width, dtype=np.float64)
    shifts = np.zeros(width, dtype=np.float64)
    for stage in sequence.stages:
        if isinstance(stage, ColumnProjectionObservationStage):
            selected = list(stage.plan.columns)
            mapping = [mapping[c] for c in selected]
            scales, shifts = scales[selected], shifts[selected]
        elif isinstance(stage, MeasurementObservationStage):
            for measurement in stage.specs:
                if measurement.kind != "affine":
                    return unavailable("unsupported-observation-stage")
                control = measurement.controls
                if control["scale"] == 0:
                    return unavailable("noninvertible-affine-map")
                columns = list(measurement.columns)
                scales[columns] *= control["scale"]
                shifts[columns] = shifts[columns] * control["scale"] + control["shift"]
        else:
            return unavailable("unsupported-observation-stage")
    if not np.isfinite(scales).all() or not np.isfinite(shifts).all() or np.any(scales == 0):
        return unavailable("noninvertible-affine-map")
    observed = task.inputs[list(indices)].numpy()
    if not np.isfinite(observed).all():
        return unavailable("missing-observed-values")
    restored = np.full((len(indices), width), np.nan, dtype=np.float64)
    for column, original in enumerate(mapping):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = (observed[:, column] - shifts[column]) / scales[column]
        original_values = source.inputs[list(indices), original].numpy()
        if not np.allclose(values, original_values, rtol=1e-12, atol=1e-12):
            return unavailable("affine-roundtrip-loss")
        restored[:, original] = values
    if recipe["version"] == "native-causal-v1":
        probabilities, reason = native_observed_probabilities(
            recipe, restored, source.inputs[list(indices)].numpy(), limits=limits
        )
        if reason is not None:
            return unavailable(reason)
        return {**report, "status": "EXACT_FROZEN_MECHANISM", "probabilities": probabilities}
    weights = np.asarray(json.loads(source.mechanism_json)["weights"], dtype=np.float64)
    needed = [
        i for i in range(len(weights)) if recipe["separation"] != 0 and np.any(weights[i] != 0)
    ]
    if any(i not in mapping for i in needed):
        return unavailable("active-source-column-unobserved")
    with np.errstate(over="ignore", invalid="ignore"):
        delta = np.abs(restored[:, needed] - source.inputs[list(indices)].numpy()[:, needed])
        error = (delta @ np.abs(weights[needed])) * abs(recipe["separation"])
    if not np.isfinite(error).all() or np.any(error > 1e-12):
        return unavailable("affine-logit-error-bound")
    scores = np.zeros((len(indices), weights.shape[1]), dtype=np.float64)
    for original in needed:
        scores += restored[:, original, None] * weights[original]
    offsets = recipe["class_offsets"] or [0.0] * weights.shape[1]
    logits = torch.tensor(recipe["separation"] * scores + offsets)
    if not torch.isfinite(logits).all():
        return unavailable("nonfinite-reconstructed-logits")
    if task.task_type == "binary":
        positive = torch.sigmoid(logits[:, 0])
        probabilities = torch.stack((1 - positive, positive), dim=1)
    else:
        probabilities = torch.softmax(logits, dim=1)
    return {
        **report,
        "status": "EXACT_FROZEN_MECHANISM",
        "probabilities": [[float(v) for v in row] for row in probabilities],
    }
