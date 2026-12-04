"""Bounded diagnostics for retained independent edge-scale calibration."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.distribution_edge_noise import (
    distribution_edge_from_dict,
    generate_distribution_edges,
)
from r0.modules.priors.lib.training_task import TrainingTask


def distribution_edge_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    record = json.loads(task.recipe_json)
    recipe = distribution_edge_from_dict(record["recipe"], limits=limits or CausalLimits())
    expected = generate_distribution_edges(recipe, seed=record["seed"], task_id=record["task_id"])
    if (
        task.mechanism_json != expected.mechanism_json
        or task.source_task_id != expected.source_task_id
        or task.episode_id != expected.episode_id
        or task.classes != expected.classes
        or task.feature_schema != expected.feature_schema
        or any(
            not torch.equal(getattr(task, key).cpu(), getattr(expected, key))
            for key in ("inputs", "targets", "scores", "context_indices", "query_indices")
        )
        or (task.probabilities is None) != (expected.probabilities is None)
        or task.probabilities is not None
        and (
            expected.probabilities is None
            or not torch.equal(task.probabilities.cpu(), expected.probabilities)
        )
    ):
        raise ValueError("distribution-scaled edge record differs from replay")
    card = json.loads(expected.mechanism_json)
    for key in ("inputs", "scores", "targets"):
        add(
            key,
            key.title(),
            [],
            "retained distribution-scaled structural edges",
            getattr(expected, key)[list(indices)],
            {"scales": card["scales"], "fit_scope": card["fit_scope"]} if key == "inputs" else {},
        )
    return {
        "version": "generation-graph-v1",
        "episode_id": task.episode_id,
        "rows": list(indices),
        "component": None,
        "component_count": 0,
        "signal_max_error": 0.0,
        "target_max_error": 0.0,
        "fit_scope": card["fit_scope"],
        "edge_scales": card["scales"],
    }
