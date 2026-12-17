"""A direct context-to-query path for the v2 pilot learner."""

import math
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from .learner import TinyLearner


def readout(
    model: "TinyLearner",
    rows: torch.Tensor,
    numeric: torch.Tensor,
    categories: torch.Tensor,
    targets: torch.Tensor,
    regression: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learn a correction to a smoothed, distance-weighted label distribution.

    The query norm cancels inside softmax. No query participates in another
    query's normalization. Inputs are already standardized on the context.
    """
    hidden_layer = model.regression_hidden if regression else model.class_hidden
    output = model.regression_output if regression else model.class_output
    if model.config.context_readout:
        rows = F.layer_norm(rows.float(), (rows.shape[-1],))
    hidden = F.gelu(hidden_layer(rows))
    raw = output(hidden)
    if not model.config.context_readout:
        return hidden, raw

    with torch.autocast(device_type=raw.device.type, enabled=False):
        c = targets.shape[-2] if regression else targets.shape[-1]
        # Fixed category codes preserve equality without imposing ordinal distances.
        features = torch.cat(
            (numeric.clamp(-5, 5).unsqueeze(-1), model.category_codes[categories]), -1
        ).flatten(-2)
        keys = features[..., :c, :]
        labels = targets.float() if regression else F.one_hot(targets, raw.shape[-1]).float()
        penalty = keys.square().sum(-1).unsqueeze(-2) * 0.5
        scale = 2 / math.sqrt(numeric.shape[-1])
        # Bound the temporary score matrix even for large evaluation contexts.
        chunk = max(1, 4_194_304 // (keys.numel() // keys.shape[-1]))
        parts: list[torch.Tensor] = []
        for query in torch.split(features[..., c:, :], chunk, dim=-2):
            weights = ((query @ keys.transpose(-2, -1) - penalty) * scale).softmax(-1)
            parts.append(weights @ labels)
        base = torch.cat(parts, dim=-2)
        if not regression:
            # One uniform pseudo-observation spread over all output channels.
            base = (base + 1 / (c * raw.shape[-1])).log()
        return hidden, base + raw.float()
