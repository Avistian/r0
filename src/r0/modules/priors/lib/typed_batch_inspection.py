"""Original-row traces for native typed batch captures and final ancestral states."""

from collections.abc import Callable, Sequence
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_batch_task import validate_typed_batch_task


def typed_batch_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    recipe = validate_typed_batch_task(task, limits=limits or CausalLimits())
    rows = list(indices)
    batch = recipe.batch
    for i, node in enumerate(batch.nodes):
        prefix = f"typed-batch-{i}"
        parents = [f"typed-batch-{p}-state" for p in batch.plan.mechanisms.nodes[i].parents]
        add(
            prefix + "-function",
            f"Node {i} actual function output",
            parents,
            "fit and evaluate on actual parent rows",
            torch.tensor(node.calibration.sample, dtype=torch.float64)[rows],
            {"fit_digest": node.calibration.digest},
        )
        for category in (c for c in batch.categories if c.node == i):
            name = f"category-{category.variable}"
            add(
                name + "-fit-input",
                "Actual converter fit input",
                [prefix + "-function"],
                "fitted preprocessing before category conversion",
                torch.tensor(category.fitted.calibration.sample, dtype=torch.float64)[rows],
                {"fit_digest": category.fitted.calibration.digest},
            )
            add(
                name + "-scores",
                "Category scores",
                [name + "-fit-input"],
                "frozen fitted converter",
                torch.tensor(category.scores, dtype=torch.float64)[rows],
                {},
            )
            add(
                name + "-probabilities",
                "Category probabilities",
                [name + "-scores"],
                "declared converter probabilities",
                torch.tensor(category.probabilities, dtype=torch.float64)[rows],
                {},
            )
            add(
                name + "-capture",
                "Captured category",
                [name + "-probabilities"],
                "capture before noise and importance",
                torch.tensor(category.categories)[rows, None],
                {
                    "vocabulary": category.fitted.converter.vocabulary,
                    "uniforms": [category.uniforms[r] for r in rows] if category.uniforms else None,
                },
            )
        add(
            prefix + "-state",
            f"Node {i} final state",
            [
                prefix + "-function",
                *[
                    f"category-{c.variable}-fit-input"
                    if c.fitted.converter.mode.endswith("_id")
                    else f"category-{c.variable}-capture"
                    for c in batch.categories
                    if c.node == i
                ],
            ],
            "converted representation, structural noise, then node importance",
            torch.tensor(node.state, dtype=torch.float64)[rows],
            {"sigma": node.plan.sigma, "importance": node.plan.importance},
        )
        add(
            prefix + "-readout",
            f"Node {i} numerical readouts",
            [prefix + "-function"],
            "declared numerical converter capture policy",
            torch.tensor(node.readout, dtype=torch.float64)[rows],
            {},
        )
    spans = (*batch.plan.layout.spans[0], *batch.plan.layout.spans[1])
    dependencies = [
        f"category-{j}-capture"
        if batch.plan.categories[j] is not None
        else f"typed-batch-{node}-readout"
        for j, (node, _, _) in enumerate(spans)
    ]
    add(
        "observed",
        "Observed inputs",
        dependencies[:-1],
        "declared numeric and category captures",
        task.inputs[rows],
        {"original_rows": rows},
    )
    add(
        "scores",
        "Target scores",
        [
            f"category-{len(spans) - 1}-scores"
            if batch.plan.categories[-1] is not None
            else dependencies[-1]
        ],
        "captured target converter scores",
        task.scores[rows],
        {},
    )
    add(
        "target",
        "Targets",
        ["scores"],
        "native captured variable",
        task.targets[rows, None],
        {"classes": task.classes},
    )
    return {
        "version": "generation-graph-v1",
        "family": "typed_batch_graph",
        "recipe_version": recipe.version,
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
    }
