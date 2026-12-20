"""Interleave untied column and row blocks without changing which tokens cross rows."""

from typing import TYPE_CHECKING

import torch

from .tabicl_attention import Block, InducedColumn

if TYPE_CHECKING:
    from .tabicl_schedule import TableSchedule


def interleave(
    cells: torch.Tensor,
    cls: torch.Tensor,
    context: int,
    row: Block,
    column: InducedColumn,
    tile: "TableSchedule",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the row states, then let only the feature slots exchange context."""
    b, n, f, d = cells.shape

    def across(x: torch.Tensor) -> torch.Tensor:
        return row(x, packed=tile.packed, bf16_grid=tile.bf16_grid)

    def down(x: torch.Tensor) -> torch.Tensor:
        return column(
            x,
            context,
            packed=tile.packed,
            bf16_grid=tile.bf16_grid,
            share_queries=tile.compact_queries,
        )

    grid = torch.cat((cls.expand(b * n, -1, -1), cells.flatten(0, 1)), dim=1)
    rows = torch.cat([tile.apply(across, x) for x in torch.split(grid, tile.rows)])
    # Keep one full context per feature, even when a tile spans adjacent tables.
    cols = rows[:, 4:].reshape(b, n, f, d).transpose(1, 2).reshape(-1, n, d)
    result = torch.cat([tile.apply(down, x) for x in torch.split(cols, tile.columns)])
    return result.reshape(b, f, n, d).transpose(1, 2), rows[:, :4].contiguous()
