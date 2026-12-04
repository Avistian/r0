"""Bounded distributions of authenticated context buffers, never rejected-row guesses."""

from typing import Any

import numpy as np
import torch

from r0.modules import priors as p


def distribution(values: torch.Tensor) -> dict[str, Any]:
    data = values.detach().cpu().double().numpy().reshape(-1)
    observed = data[np.isfinite(data)]
    result: dict[str, Any] = {
        "count": len(data),
        "observed": len(observed),
        "missing": int(np.isnan(data).sum()),
    }
    if not len(observed):
        return {**result, "histogram": {"counts": [], "edges": []}}
    magnitude = float(np.max(np.abs(observed)))
    scaled = observed / magnitude if magnitude else observed
    low, high = float(scaled.min()), float(scaled.max())
    minimum, maximum = observed.min(), observed.max()
    edges = np.unique(
        np.concatenate(
            (
                [minimum],
                np.clip(np.linspace(low, high, 17) * magnitude, minimum, maximum),
                [maximum],
            )
        )
    )
    if len(edges) == 1:
        counts = [len(observed)]
        edges = np.array([observed[0], observed[0]])
    else:
        counts = np.histogram(observed, bins=edges)[0].tolist()
    return {
        **result,
        "min": float(observed.min()),
        "max": float(observed.max()),
        "histogram": {"counts": counts, "edges": edges.tolist()},
    }


def context_distributions(task: p.TrainingTask, column: int | None) -> dict[str, Any]:
    context = task.context_indices
    targets = task.targets[context]
    result: dict[str, Any] = {
        "scope": "all context rows only; query labels and values excluded from these charts",
        "rows": len(context),
        "total_rows": len(task.inputs),
        "features": task.inputs.shape[1],
        "source_task_id": task.source_task_id,
        "episode_id": task.episode_id,
        "feature_column": column,
        "feature": None if column is None else distribution(task.inputs[context, column]),
        "target": distribution(targets),
    }
    if task.classes:
        result["target"] = {
            "categories": list(task.classes),
            "counts": [int((targets == index).sum()) for index in range(len(task.classes))],
            "count": len(context),
        }
    return result
