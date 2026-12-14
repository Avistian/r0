"""Versioned evaluation policy. Preserve the seed namespace of the matching unblocked task."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from r0.modules.priors.lib.linear_versions import CHUNKED_LINEAR, FP32_LINEAR

if TYPE_CHECKING:
    from r0.modules.priors.lib.causal import CausalRecipe
    from r0.modules.priors.lib.linear import LinearRecipe

VERSION = CHUNKED_LINEAR
VERSIONS = (CHUNKED_LINEAR, FP32_LINEAR)
ROWS = 1024


def seed_version(controls: dict[str, Any]) -> str:
    if controls["version"] != VERSION:
        return controls["version"]
    if controls["features"] > 256:
        return "linear-production-v2"
    return "linear-production-v1" if controls["rows"] > 20_000 else "linear-v1"


def input_tensor(
    task: "LinearRecipe",
    values: np.ndarray[tuple[int, ...], np.dtype[np.float32 | np.float64]],
    device: str,
) -> torch.Tensor:
    # Each input draw owns its array. The CPU result can reuse that storage.
    if task.version in VERSIONS:
        return torch.as_tensor(values, device=device)
    return torch.tensor(values, dtype=torch.float64, device=device)


def gaussian_inputs(
    task: "LinearRecipe", rng: Callable[..., np.random.Generator], device: str
) -> torch.Tensor:
    if task.version not in VERSIONS:
        x = np.column_stack([rng("input", j).normal(size=task.rows) for j in range(task.features)])
        return torch.tensor(x, dtype=torch.float64, device=device)
    dtype = np.float32 if task.version == FP32_LINEAR else np.float64
    x = np.empty((task.rows, task.features), dtype=dtype)
    for j in range(task.features):
        stream = rng("input", j)
        for start in range(0, task.rows, ROWS):
            block = x[start : start + ROWS, j]
            block[:] = stream.standard_normal(size=len(block), dtype=dtype)
    return torch.as_tensor(x, device=device)


def analytic_scores(
    task: "LinearRecipe", card: dict[str, Any], inputs: torch.Tensor
) -> torch.Tensor:
    from r0.modules.priors.lib.signals import evaluate_mechanism

    if task.version not in VERSIONS:
        return evaluate_mechanism(card, inputs)
    # Fourier and smooth evaluators already project at most 256 rows at once.
    if card["version"] in ("fourier-v1", "smooth-v1"):
        card["row_chunk_size"] = 256
        return evaluate_mechanism(card, inputs)
    card["row_chunk_size"] = ROWS
    return torch.cat(
        [
            evaluate_mechanism(card, inputs[start : start + ROWS])
            for start in range(0, len(inputs), ROWS)
        ]
    )


def merge_diagnostics(total: list[dict[str, Any]], block: list[dict[str, Any]]) -> None:
    """Recover integral boundary counts and apply each threshold across all emitted rows."""
    if not total:
        total.extend(block)
        return
    for accumulated, part in zip(total, block, strict=True):
        before, count = accumulated["rows"], part["rows"]
        fractions = [
            (round(a * before) + round(b * count)) / (before + count)
            for a, b in zip(
                accumulated["boundary_fraction"], part["boundary_fraction"], strict=True
            )
        ]
        accumulated["rows"] += count
        accumulated["boundary_fraction"] = fractions
        flags = [
            f for f in accumulated["flags"] if f not in ("inactive_relu", "saturated_activation")
        ]
        kind = accumulated["kind"]
        if kind in ("tanh", "sigmoid", "hardtanh", "relu6", "relu") and any(
            x >= accumulated["fraction_threshold"] for x in fractions
        ):
            flags.append("inactive_relu" if kind == "relu" else "saturated_activation")
        accumulated["flags"] = flags


def supports_causal_blocks(recipe: "CausalRecipe") -> bool:
    from r0.modules.priors.lib.causal_activations import CausalActivation
    from r0.modules.priors.lib.causal_nodes import ActivatedCausalNode, CausalNode

    return recipe.node_pipelines is None and not any(
        type(node) not in (CausalNode, ActivatedCausalNode)
        or isinstance(node, ActivatedCausalNode)
        and any(
            type(a) is not CausalActivation for a in (node.input_activation, node.output_activation)
        )
        for node in recipe.nodes
    )


def causal_readouts(
    recipe: "CausalRecipe",
    rng: Callable[..., np.random.Generator],
    device: str,
    diagnostics: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor]:
    from functools import cache

    from r0.modules.priors.lib.causal_evaluation import causal_values

    if not supports_causal_blocks(recipe):
        raise ValueError("chunked causal emission requires Gaussian affine or activated nodes")
    # Keep one continuous Gaussian stream per node and channel, including the tail.
    streams = cache(rng)
    rows = recipe.task.rows
    fp32 = recipe.task.version == FP32_LINEAR
    inputs = torch.empty(
        (rows, len(recipe.observed)), dtype=torch.float32 if fp32 else torch.float64, device=device
    )
    scores = inputs.new_empty((rows, len(recipe.target)))
    for start in range(0, rows, ROWS):
        end = min(start + ROWS, rows)
        readouts: list[torch.Tensor] = []
        block: list[dict[str, Any]] = []
        causal_values(
            recipe.nodes,
            end - start,
            streams,
            device,
            fp32=fp32,
            diagnostics=block if recipe.version == "causal-v2" else None,
            readout_values=readouts,
        )
        merge_diagnostics(diagnostics, block)
        for out, refs in ((inputs, recipe.observed), (scores, recipe.target)):
            torch.stack([readouts[i][:, j] for i, j in refs], dim=1, out=out[start:end])
    return inputs, scores


def retained_bytes(task: "LinearRecipe") -> int:
    """Full inputs, scores, target-adapter scratch, split indices and labels."""
    outputs = task.classes if task.task_type == "multiclass" else 1
    feature_bytes = 4 if task.version == FP32_LINEAR else 8
    return task.rows * (feature_bytes * task.features + 8 * (8 * outputs + 8))
