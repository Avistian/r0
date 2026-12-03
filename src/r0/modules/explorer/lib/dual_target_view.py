"""Fixed-boundary paired labels, validated against original task replay."""

import io
import json
import math
import zipfile
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.explorer.lib.exports import replay_bundle


def _pair(
    task: p.TrainingTask, boundaries: Sequence[float] | None, limits: p.CausalLimits
) -> tuple[p.TrainingTask, p.TrainingTask, tuple[float, ...], bool]:
    if type(limits) is not p.CausalLimits:
        raise ValueError("dual target inspection requires public caller limits")
    if len(task.inputs) > 4096 or task.inputs.shape[1] > 256:
        raise ValueError("dual target view is bounded to 4096 rows and 256 features")
    if task.inputs.numel() * task.inputs.element_size() * 8 > limits.working_bytes:
        raise ValueError("dual target replay exceeds caller working-byte limit")
    record = json.loads(task.recipe_json)
    if (
        record.get("observation")
        or task.observation_truth is not None
        or task.missing_mask is not None
    ):
        raise ValueError("observed target pipelines require a separate retained target mapping")
    recipe = p.recipe_from_dict(record["recipe"], limits=limits)
    retained = isinstance(recipe, p.DualTargetRecipe)
    if retained:
        assert isinstance(recipe, p.DualTargetRecipe)
        if boundaries is not None:
            p.DualTargetRecipe(recipe.base, tuple(boundaries))
        if boundaries is not None and tuple(boundaries) != recipe.boundaries:
            raise ValueError("retained dual-target boundaries cannot be overridden")
        base, cutpoints = recipe.base, recipe.boundaries
    else:
        if task.task_type != "regression":
            raise ValueError("select a regression dataset or a retained dual-target recipe")
        base, cutpoints = recipe, (0.0,) if boundaries is None else tuple(boundaries)
    # The public constructor admits exact finite increasing cutpoints; the public
    # generator preserves its dtype cast and upper-class equality semantics.
    p.DualTargetRecipe(base, cutpoints)
    pair = p.generate_dual_targets(
        base, boundaries=cutpoints, seed=record["seed"], task_id=record["task_id"]
    )
    expected = pair.classification if retained else pair.regression
    for key in (
        "source_task_id",
        "episode_id",
        "task_type",
        "classes",
        "feature_schema",
        "target_origin",
        "mechanism_json",
    ):
        if getattr(task, key) != getattr(expected, key):
            raise ValueError("dual target identity differs from original frozen replay")
    for key in ("inputs", "targets", "scores", "probabilities", "context_indices", "query_indices"):
        actual, wanted = getattr(task, key), getattr(expected, key)
        if actual is None or wanted is None:
            if actual is not wanted:
                raise ValueError("dual target values differ from original frozen replay")
        elif actual.dtype != wanted.dtype or not torch.equal(actual.cpu(), wanted.cpu()):
            raise ValueError("dual target values differ from original frozen replay")
    return (
        (pair.regression if retained else task),
        (task if retained else pair.classification),
        cutpoints,
        retained,
    )


def _mapping(
    regression: p.TrainingTask, classification: p.TrainingTask, boundaries: tuple[float, ...]
) -> dict[str, Any]:
    effective = torch.tensor(boundaries, dtype=regression.targets.dtype)
    values = np.asarray(effective.numpy()).tolist()
    return {
        "version": "explorer-dual-target-mapping-v1",
        "boundaries": list(boundaries),
        "effective_boundaries": [
            value if math.isfinite(value) else "Infinity" if value > 0 else "-Infinity"
            for value in values
        ],
        "target_dtype": str(regression.targets.dtype),
        "equality": "upper-class",
        "rule": "class = number of effective cutpoints <= emitted regression target",
        "interval_rule": "lower boundary inclusive; upper boundary exclusive",
        "classes": list(classification.classes),
        "class_counts": torch.bincount(
            classification.targets.cpu(), minlength=len(classification.classes)
        )
        .numpy()
        .tolist(),
        "count_scope": "all original rows; diagnostic labels include query rows",
        "regression_source_task_id": regression.source_task_id,
        "regression_episode_id": regression.episode_id,
        "classification_source_task_id": classification.source_task_id,
        "classification_episode_id": classification.episode_id,
        "total_rows": len(regression.inputs),
        "provenance": (
            "named r0 fixed-boundary mapping; not a claim about an undisclosed peer method"
        ),
        "meaning": "Fixed boundaries on emitted regression targets; no fitting or class balancing.",
    }


def inspect_dual_target_view(
    task: p.TrainingTask,
    indices: Sequence[int],
    *,
    boundaries: Sequence[float] | None = None,
    limits: p.CausalLimits | None = None,
) -> dict[str, Any]:
    """Return privileged paired labels without changing the displayed task."""
    if not 1 <= len(indices) <= 16 or any(
        type(i) is not int or not 0 <= i < len(task.inputs) for i in indices
    ):
        raise ValueError("dual target view needs 1..16 original row indices")
    regression, classification, cutpoints, retained = _pair(
        task, boundaries, p.CausalLimits() if limits is None else limits
    )
    rows = list(indices)
    context = set(np.asarray(regression.context_indices.cpu().numpy()).tolist())
    mapping = _mapping(regression, classification, cutpoints)
    return {
        **mapping,
        "episode_id": task.episode_id,
        "source_task_id": task.source_task_id,
        "mode": "retained mapping" if retained else "paired diagnostic from regression",
        "visibility": "privileged paired targets; query labels are not predictor inputs",
        "rows": rows,
        "row_roles": ["context" if row in context else "query" for row in rows],
        "regression_values": regression.targets[rows].cpu().numpy().tolist(),
        "class_indices": classification.targets[rows].cpu().numpy().tolist(),
        "class_labels": [classification.classes[int(classification.targets[row])] for row in rows],
    }


def export_dual_target_pair(
    task: p.TrainingTask,
    *,
    boundaries: Sequence[float] | None = None,
    limits: p.CausalLimits | None = None,
    max_bytes: int = 32 * 1024**2,
) -> bytes:
    """Export both complete replay bundles with separate predictor/truth arrays."""
    cap = p.CausalLimits() if limits is None else limits
    if type(max_bytes) is not int or not 65536 <= max_bytes <= min(32 * 1024**2, cap.working_bytes):
        raise ValueError("paired export requires 64 KiB..32 MiB within caller working bytes")
    regression, classification, cutpoints, _ = _pair(task, boundaries, cap)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, paired in (
            ("regression.zip", regression),
            ("classification.zip", classification),
        ):
            archive.writestr(name, replay_bundle(paired, max_bytes=max_bytes))
            if output.tell() > max_bytes:
                raise ValueError("paired export exceeds output byte limit")
        archive.writestr(
            "mapping.json",
            json.dumps(_mapping(regression, classification, cutpoints), allow_nan=False),
        )
    if output.tell() > max_bytes:
        raise ValueError("paired export exceeds output byte limit")
    return output.getvalue()
