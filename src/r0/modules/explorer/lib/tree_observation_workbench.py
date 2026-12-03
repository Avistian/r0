"""Privileged clean-source tree diagnostics behind verified observation custody."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from r0.modules import priors as p


def inspect_observed_trees(
    task: p.TrainingTask,
    indices: Sequence[int],
    inspect: Callable[[p.TrainingTask, Sequence[int]], dict[str, Any]],
) -> dict[str, Any]:
    source = p.restore_observation_source(task)
    if (
        source.observation_truth is not None
        or source.missing_mask is not None
        or len(source.inputs) != len(task.inputs)
        or len(source.targets) != len(task.targets)
        or not torch.equal(source.context_indices, task.context_indices)
        or not torch.equal(source.query_indices, task.query_indices)
    ):
        raise ValueError("restored source does not preserve original row/split identities")
    result = inspect(source, indices)
    result["clean_source"] = {
        "episode_id": source.episode_id,
        "source_task_id": source.source_task_id,
        "targets": result["targets"],
        "scores": result["scores"],
        "probabilities": result["probabilities"],
        "visibility": "privileged clean source",
        "row_binding": "Validated observation restoration preserves original rows and split.",
        "input_columns": source.inputs.shape[1],
    }
    result.update(
        episode_id=task.episode_id,
        source_task_id=task.source_task_id,
        targets=np.asarray(task.targets[list(indices)].detach().cpu().numpy()).tolist(),
        scores=np.asarray(task.scores[list(indices)].detach().cpu().numpy()).tolist(),
        probabilities=None
        if task.probabilities is None
        else np.asarray(task.probabilities[list(indices)].detach().cpu().numpy()).tolist(),
    )
    result["notice"] = (
        "Privileged clean-source tree inspection. Paths and occupancy use restored source "
        "values, not masked, encoded or transformed learner inputs. " + result["notice"]
    )
    for tree in result["trees"]:
        tree["occupancy_scope"] = "privileged clean source: " + tree["occupancy_scope"]
        tree["semantics"]["input_visibility"] = "privileged clean source"
    return result
