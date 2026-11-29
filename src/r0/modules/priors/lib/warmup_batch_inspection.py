"""Inspect emitted warm-up datasets without presenting discarded rows as observations."""

from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.joint_root_realization import JointRootRealization
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.warmup_batch_task import validate_warmup_batch_task


def warmup_batch_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    recipe = validate_warmup_batch_task(task, limits=limits or CausalLimits())
    continuation = recipe.continuation
    first, latest = continuation.first, continuation.latest
    rows = list(indices)
    plans = (
        first.plan.mechanisms.nodes if isinstance(first, TypedBatchGraphPass) else first.plan.nodes
    )
    for i, node in enumerate(latest.nodes):
        prefix = f"warmup-emission-{i}"
        parents = [f"warmup-emission-{p}-state" for p in plans[i].parents]
        if node.root is not None:
            value = torch.tensor(node.root.outputs, dtype=torch.float64)
        else:
            mechanism = first.nodes[i].mechanism
            assert not isinstance(mechanism, JointRootRealization)
            incoming = torch.cat(
                [
                    torch.tensor(latest.nodes[p].state, dtype=torch.float64)
                    for p in plans[i].parents
                ],
                dim=1,
            )
            value = evaluate_admitted_function(mechanism.function, incoming)
        add(
            prefix + "-function",
            f"Node {i} emitted function output",
            parents,
            "fresh root or retained descendant function",
            value[rows],
            {},
        )
        pre_category = PipelineEvaluation(node.parameters.pipeline, i, None).before_noise(value)
        add(
            prefix + "-pre-category",
            f"Node {i} converter input",
            [prefix + "-function"],
            "retained transforms with redrawn channel weights",
            pre_category[rows],
            {},
        )
        add(
            prefix + "-state",
            f"Node {i} emitted state",
            [prefix + "-pre-category"],
            "fresh root or retained descendant function, retained fits, redrawn parameters",
            torch.tensor(node.state, dtype=torch.float64)[rows],
            {
                "warmup_passes": 1,
                "emitted_pass": 1,
                "first_fit_digest": first.nodes[i].calibration.digest,
                "sigma": node.parameters.sigma,
                "importance": node.parameters.pipeline.node_importance,
            },
        )
        add(
            prefix + "-readout",
            f"Node {i} numerical readout",
            [prefix + "-function"],
            "retained numerical capture policy",
            torch.tensor(node.readout, dtype=torch.float64)[rows],
            {},
        )
    for category in latest.categories:
        prefix = f"warmup-category-{category.variable}"
        add(
            prefix + "-probabilities",
            "Emitted category probabilities",
            [f"warmup-emission-{category.node}-pre-category"],
            "retained converter before structural noise and importance",
            torch.tensor(category.probabilities, dtype=torch.float64)[rows],
            {},
        )
        add(
            prefix + "-capture",
            "Emitted category capture",
            [prefix + "-probabilities"],
            "native captured variable",
            torch.tensor(category.categories)[rows, None],
            {"uniforms": [category.uniforms[r] for r in rows] if category.uniforms else None},
        )
    add(
        "observed",
        "Emitted inputs",
        [],
        "second-pass observations",
        task.inputs[rows],
        {"original_rows": rows},
    )
    add("scores", "Emitted target scores", [], "second-pass target scores", task.scores[rows], {})
    add(
        "target",
        "Targets",
        ["scores"],
        "native capture or shared numerical adapter",
        task.targets[rows, None],
        {"classes": task.classes},
    )
    return {
        "version": "generation-graph-v1",
        "family": "warmup_batch_graph",
        "recipe_version": recipe.version,
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "warmup_passes": 1,
        "emitted_pass": 1,
    }
