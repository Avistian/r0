"""Emit a frozen standalone network from a single Gaussian stream in blocks."""

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from r0.modules.priors.lib import row_chunks
from r0.modules.priors.lib.functional_causal_evaluation import functional_card, functional_rng
from r0.modules.priors.lib.functional_node_evaluation import constant_diagnostic
from r0.modules.priors.lib.linear_versions import FP32_LINEAR
from r0.modules.priors.lib.network_evaluation import evaluate_network
from r0.modules.priors.lib.task_output import complete_task
from r0.modules.priors.lib.training_task import TrainingTask

if TYPE_CHECKING:
    from r0.modules.priors.lib.network_recipe import NetworkRecipe


def generate_network_blocks(
    recipe: "NetworkRecipe", *, seed: int, task_id: int, device: str
) -> TrainingTask:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("seed and task_id must be integers in [0, 2**63)")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("select an available CPU/CUDA device; no fallback")

    def rng(*keys: object) -> np.random.Generator:
        return functional_rng(seed, task_id, *keys)

    runtime = recipe.block_runtime()
    task = recipe.task
    fp32 = task.version == FP32_LINEAR
    inputs = torch.empty(
        (task.rows, task.features), dtype=torch.float32 if fp32 else torch.float64, device=device
    )
    scores = inputs.new_empty((task.rows, recipe.function.output_width))
    # Standalone networks have an identity root map, zero structural noise,
    # and frozen masks. Use the same row-major Gaussian stream across blocks.
    root = rng("root-base", 0)
    activations: list[dict[str, Any]] = []
    for start in range(0, task.rows, row_chunks.ROWS):
        part = inputs[start : start + row_chunks.ROWS]
        part.copy_(
            torch.as_tensor(
                root.standard_normal(
                    size=tuple(part.shape), dtype=np.float32 if fp32 else np.float64
                )
            )
        )
        block: list[dict[str, Any]] = []
        scores[start : start + len(part)] = evaluate_network(
            recipe.function, part, diagnostics=block
        )
        row_chunks.merge_diagnostics(activations, block)
    diagnostics: list[dict[str, Any]] = []
    for i, values in enumerate((inputs, scores)):
        if i:
            diagnostics.extend({"node": i, **entry} for entry in activations)
        for stage in ("function", "state"):
            constant_diagnostic(values, i, stage, diagnostics)
    card = functional_card(runtime, scores, diagnostics, seed=seed, task_id=task_id)
    card["row_chunk_size"] = row_chunks.ROWS
    admission = card["resource_admission"]
    admission["retained_output_bytes"] = row_chunks.retained_bytes(task)
    admission["estimated_working_bytes"] += admission["retained_output_bytes"]
    return complete_task(
        task, asdict(recipe), card, inputs, scores, seed=seed, task_id=task_id, rng=rng
    )
