"""Headless original-row inspection of retained batch fits, captures and final states."""

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.batch_graph_task import validate_batch_graph_task
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.joint_root_realization import JointRootRealization
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.training_task import TrainingTask


def batch_graph_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    recipe = validate_batch_graph_task(task, limits=limits or CausalLimits())
    batch = recipe.batch
    rows = list(indices)
    for i, node in enumerate(batch.nodes):
        parents = batch.request.parents[i]
        incoming = (
            torch.tensor(node.mechanism.calibration.values, dtype=torch.float64)
            if isinstance(node.mechanism, JointRootRealization)
            else torch.cat(
                [torch.tensor(batch.nodes[p].state, dtype=torch.float64) for p in parents], dim=1
            )
        )
        prefix = f"batch-{i}"
        add(
            prefix + "-input",
            f"Node {i} actual inputs",
            [f"batch-{p}-state" for p in parents],
            "retained root rows" if not parents else "actual final parent rows",
            incoming[rows],
            {"original_rows": rows},
        )
        value = torch.tensor(node.calibration.sample, dtype=torch.float64)
        add(
            prefix + "-function",
            f"Node {i} fitted function output",
            [prefix + "-input"],
            "function fitted on this actual batch",
            value[rows],
            {"fit_digest": node.calibration.digest},
        )
        evaluation = PipelineEvaluation(node.pipeline, i, None)
        before = evaluation.before_noise(value)
        add(
            prefix + "-converted",
            f"Node {i} converted state",
            [prefix + "-function"],
            "frozen preprocessing and declared converter state",
            before[rows],
            asdict(node.pipeline),
        )
        add(
            prefix + "-state",
            f"Node {i} final state",
            [prefix + "-converted"],
            "structural noise then node importance",
            torch.tensor(node.state, dtype=torch.float64)[rows],
            {"sigma": node.plan.sigma, "importance": node.plan.importance},
        )
        add(
            prefix + "-readout",
            f"Node {i} captured readout",
            [prefix + "-converted"],
            "reserved captures before structural noise and importance",
            torch.tensor(node.readout, dtype=torch.float64)[rows],
            {"original_rows": rows},
        )
    add(
        "observed",
        "Observed inputs",
        [f"batch-{i}-readout" for i, _ in batch.request.observed],
        "select declared observed channels",
        task.inputs[rows],
        {"references": batch.request.observed},
    )
    add(
        "scores",
        "Target scores",
        [f"batch-{i}-readout" for i, _ in batch.request.target],
        "select declared target channels",
        task.scores[rows],
        {"references": batch.request.target},
    )
    add(
        "target",
        "Targets",
        ["scores"],
        "shared target adapter and fixed identity draws",
        task.targets[rows, None],
        {"task_type": task.task_type},
    )
    return {
        "version": "generation-graph-v1",
        "family": "batch_graph",
        "recipe_version": recipe.version,
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
    }
