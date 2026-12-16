"""Recompute embedding/group projections in bounded row chunks on the scaled path."""

from typing import TYPE_CHECKING

import torch
from torch.nn.functional import embedding
from torch.utils.checkpoint import checkpoint  # pyright: ignore[reportUnknownVariableType] -- upstream torch stub

if TYPE_CHECKING:
    from r0.modules.model.lib.learner import TinyLearner


def embed_cells(
    model: "TinyLearner",
    numeric: torch.Tensor,
    categories: torch.Tensor,
    states: torch.Tensor,
    kinds: torch.Tensor,
) -> torch.Tensor:
    """Inputs are B×N×F and kinds B×F; no cross-row or cross-dataset grouping."""
    b, n, f = numeric.shape
    numeric = numeric.reshape(b * n, f)
    categories = categories.reshape(b * n, f)
    states = states.reshape(b * n, f)
    kinds = kinds[:, None].expand(b, n, f).reshape(b * n, f)
    count = max(1, model.config.attention_chunk_tokens // f)

    def compute(
        x: torch.Tensor, category: torch.Tensor, state: torch.Tensor, kind: torch.Tensor
    ) -> torch.Tensor:
        embedded = model.numeric(x.unsqueeze(-1))
        dtype = embedded.dtype
        cells = torch.where(
            (kind == 3)[..., None], embedding(category, model.categories).to(dtype), embedded
        )
        cells = torch.where((state == 1)[..., None], torch.zeros_like(cells), cells)
        cells = (
            cells
            + embedding(state, model.states).to(dtype)
            + embedding(kind, model.kinds).to(dtype)
        )
        cells = cells + model.columns[:f].to(dtype)[None]
        groups = torch.stack([cells.roll(-offset, dims=1) for offset in (0, 1, 3)], dim=-2)
        return model.group(groups.flatten(-2))

    chunks: list[torch.Tensor] = []
    for i in range(0, b * n, count):
        args = (
            numeric[i : i + count],
            categories[i : i + count],
            states[i : i + count],
            kinds[i : i + count],
        )
        if model.activation_checkpointing and model.training and torch.is_grad_enabled():
            chunks.append(checkpoint(compute, *args, use_reentrant=False))
        else:
            chunks.append(compute(*args))
    return (chunks[0] if len(chunks) == 1 else torch.cat(chunks)).reshape(
        b, n, f, model.config.cell_width
    )
