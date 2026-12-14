"""Evaluate structural state and explicit converter readouts with shared innovations."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.causal_activations import activate, activation_diagnostic
from r0.modules.priors.lib.causal_nodes import (
    ActivatedCausalNode,
    CausalNode,
    RootInputCausalNode,
    StochasticCausalNode,
)
from r0.modules.priors.lib.causal_stochastic import stochastic_value
from r0.modules.priors.lib.exogenous import sample_exogenous
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline, PipelineEvaluation


def causal_values(
    nodes: tuple[CausalNode, ...],
    rows: int,
    rng: Callable[..., np.random.Generator],
    device: str,
    indices: Sequence[int] | None = None,
    *,
    fp32: bool = False,
    diagnostics: list[dict[str, Any]] | None = None,
    exogenous_values: list[torch.Tensor] | None = None,
    noise_scales: list[torch.Tensor] | None = None,
    pipelines: tuple[CausalNodePipeline, ...] | None = None,
    readout_values: list[torch.Tensor] | None = None,
    pipeline_steps: list[list[tuple[str, torch.Tensor]]] | None = None,
    root_values: list[torch.Tensor | None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Replay selected original rows without retaining all intermediate task values."""
    dtype = torch.float32 if fp32 else torch.float64
    values: list[torch.Tensor] = []
    innovations: list[torch.Tensor] = []
    for i, node in enumerate(nodes):
        pipeline = (
            PipelineEvaluation(
                pipelines[i], i, diagnostics, record_steps=pipeline_steps is not None
            )
            if pipelines is not None
            else None
        )
        noise = (
            sample_exogenous(node.exogenous, rows, len(node.bias), rng, i, fp32=fp32)
            if isinstance(node, StochasticCausalNode)
            else np.column_stack(
                [
                    rng("innovation", i, j).standard_normal(
                        size=rows, dtype=np.float32 if fp32 else np.float64
                    )
                    for j in range(len(node.bias))
                ]
            )
        )
        if indices is not None:
            noise = noise[list(indices)]
        if exogenous_values is not None:
            exogenous_values.append(torch.tensor(noise, dtype=dtype, device=device))
        root_input = None
        if isinstance(node, RootInputCausalNode):
            root_draw = sample_exogenous(
                node.root_exogenous,
                rows,
                len(node.bias),
                lambda *keys: rng("root-input-v1", *keys),
                i,
                fp32=fp32,
            )
            if indices is not None:
                root_draw = root_draw[list(indices)]
            root_input = torch.tensor(root_draw, dtype=dtype, device=device)
        if root_values is not None:
            root_values.append(root_input)
        if isinstance(node, StochasticCausalNode):
            parent_values = (
                torch.cat([values[p] for p in node.parents], dim=1) if node.parents else None
            )
            value, innovation, scale = stochastic_value(
                node,
                torch.tensor(noise, dtype=dtype, device=device),
                parent_values,
                i,
                diagnostics,
                before_noise=pipeline.before_noise if pipeline is not None else None,
                root_input=root_input,
            )
            if noise_scales is not None:
                noise_scales.append(scale)
            value, readout = pipeline.finish(value) if pipeline is not None else (value, value)
            if readout_values is not None:
                readout_values.append(readout)
            if pipeline_steps is not None:
                pipeline_steps.append(pipeline.steps if pipeline is not None else [])
            values.append(value)
            innovations.append(innovation)
            continue
        if noise_scales is not None:
            noise_scales.append(
                torch.tensor(node.noise_scale, dtype=dtype, device=device).expand(len(noise), -1)
            )
        innovation = torch.tensor(noise, dtype=dtype, device=device) * torch.tensor(
            node.noise_scale, dtype=dtype, device=device
        )
        value = innovation + torch.tensor(node.bias, dtype=dtype, device=device)
        if isinstance(node, ActivatedCausalNode) and node.noise_position == "after_output":
            value = torch.zeros_like(innovation) + torch.tensor(
                node.bias, dtype=dtype, device=device
            )
        if node.parents:
            parents = torch.cat([values[p] for p in node.parents], dim=1)
            if isinstance(node, ActivatedCausalNode):
                if diagnostics is not None:
                    diagnostic = activation_diagnostic(parents, node.input_activation)
                    if diagnostic is not None:
                        diagnostics.append({"node": i, "stage": "input", **diagnostic})
                parents = activate(parents, node.input_activation)
            value = value + parents @ torch.tensor(node.weights, dtype=dtype, device=device)
        if isinstance(node, ActivatedCausalNode):
            if diagnostics is not None:
                diagnostic = activation_diagnostic(value, node.output_activation)
                if diagnostic is not None:
                    diagnostics.append({"node": i, "stage": "output", **diagnostic})
            value = activate(value, node.output_activation)
            if pipeline is not None:
                value = pipeline.before_noise(value)
            if node.noise_position == "after_output":
                value = value + innovation
        if not torch.isfinite(value).all():
            raise ValueError(f"nonfinite causal node {i}; task was not retried")
        value, readout = pipeline.finish(value) if pipeline is not None else (value, value)
        if readout_values is not None:
            readout_values.append(readout)
        if pipeline_steps is not None:
            pipeline_steps.append(pipeline.steps if pipeline is not None else [])
        values.append(value)
        innovations.append(innovation)
    return values, innovations
