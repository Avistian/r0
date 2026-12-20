"""Bound independent axes while preserving complete attention sequences."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.utils.checkpoint import checkpoint  # pyright: ignore[reportUnknownVariableType] -- upstream torch stub

from .tabicl_attention import Block, InducedColumn
from .tabicl_axial import interleave

if TYPE_CHECKING:
    from .tabicl import TabICLv2


@dataclass(frozen=True)
class TableSchedule:
    """Maximum column and row groups for one equal-width, prepared batch."""

    columns: int
    rows: int
    recompute: bool = True
    packed: bool = False
    pooled: bool = False
    bf16_grid: bool = False
    checkpoint_first: bool = False
    compact_queries: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.columns) is not int
            or type(self.rows) is not int
            or self.columns < 1
            or self.rows < 1
            or type(self.checkpoint_first) is not bool
            or (self.recompute and self.checkpoint_first)
            or any(
                type(flag) is not bool
                for flag in (
                    self.recompute,
                    self.packed,
                    self.pooled,
                    self.bf16_grid,
                    self.compact_queries,
                )
            )
        ):
            raise ValueError("invalid row or column tile")

    def apply(
        self,
        function: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        *,
        first: bool = False,
    ) -> torch.Tensor:
        enabled = self.checkpoint_first if first else self.recompute
        if not enabled or not torch.is_grad_enabled():
            return function(x)
        # No stochastic operation in these stacks. Include the input projection
        # and final row pooling in the regions to avoid saving another full grid.
        result = checkpoint(function, x, use_reentrant=False, preserve_rng_state=False)
        assert isinstance(result, torch.Tensor)
        return result


def _columns(
    net: "TabICLv2", groups: torch.Tensor, labels: torch.Tensor, schedule: TableSchedule
) -> torch.Tensor:
    b, n = groups.shape[:2]
    c = labels.size(1)
    if schedule.bf16_grid:
        device = groups.device.type
        if (
            not torch.is_autocast_enabled(device)
            or torch.get_autocast_dtype(device) != torch.bfloat16
        ):
            raise ValueError("the low precision schedule requires BF16 autocast")
        labels = labels.to(torch.bfloat16)

    def project(x: torch.Tensor) -> torch.Tensor:
        width = x.size(2)
        cells = net.group(x.transpose(1, 2).contiguous())
        column = torch.cat((cells[:, :, :c] + labels[:, None], cells[:, :, c:]), dim=2)
        state = column.flatten(0, 1)

        def first(z: torch.Tensor) -> torch.Tensor:
            return net.column[0](
                z,
                c,
                packed=schedule.packed,
                bf16_grid=schedule.bf16_grid,
                share_queries=schedule.compact_queries,
            )

        for i, block in enumerate(net.column):
            if i and net.config.trunk == "axial":
                break
            if i == 0 and schedule.checkpoint_first:
                # The two-table 4k case is just over the retention limit.
                # Recompute one block without checkpointing either full stack.
                state = schedule.apply(first, state, first=True)
            else:
                state = block(
                    state,
                    c,
                    packed=schedule.packed,
                    bf16_grid=schedule.bf16_grid,
                    share_queries=schedule.compact_queries,
                )
        return state.reshape(b, width, n, -1).transpose(1, 2)

    # Column attention has seen the entire support before restoring the table
    # axis. Keep the concatenation outside the loop to copy each output once.
    outputs = [schedule.apply(project, x) for x in torch.split(groups, schedule.columns, dim=2)]
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


def encode_rows(
    net: "TabICLv2", groups: torch.Tensor, labels: torch.Tensor, schedule: TableSchedule
) -> torch.Tensor:
    """Pass all feature tokens per row, retaining only the four pooled states."""
    b, n = groups.shape[:2]
    columns = _columns(net, groups, labels, schedule)
    cls = net.cls.to(torch.bfloat16) if schedule.bf16_grid else net.cls
    axial = net.config.trunk == "axial"
    if axial:
        for i in range(1, len(net.column)):
            row, column = net.row[i - 1], net.column[i]
            assert isinstance(row, Block)
            assert isinstance(column, InducedColumn)
            columns, cls = interleave(columns, cls, labels.size(1), row, column, schedule)
        columns = torch.cat((cls.expand(b * n, -1, -1), columns.flatten(0, 1)), dim=1)

    def pool(x: torch.Tensor) -> torch.Tensor:
        # Sixteen states repeatedly read the original feature sequence. Only
        # these states evolve, so no layer computes feature-by-feature scores.
        latent = net.row_memory
        if axial:
            tokens = x
        elif latent is None:
            tokens = torch.cat((cls.expand(len(x), -1, -1), x), dim=1)
        else:
            tokens = torch.cat((cls, latent.to(cls.dtype))).expand(len(x), -1, -1)
        for i, block in enumerate(net.row):
            if axial and i < len(net.row) - 1:
                continue
            last = schedule.pooled and i == len(net.row) - 1
            source = None if latent is None else torch.cat((tokens, x), dim=1)
            tokens = block(
                tokens,
                source,
                pooled=last,
                packed=schedule.packed,
                bf16_grid=schedule.bf16_grid,
                row_slots=0 if latent is None else latent.size(0),
            )
        return net.row_norm(tokens[:, :4]).flatten(1)

    batches = torch.split(columns if axial else columns.flatten(0, 1), schedule.rows)
    rows = torch.cat([schedule.apply(pool, x) for x in batches])
    return rows.reshape(b, n, -1)


def encode_context(
    net: "TabICLv2", rows: torch.Tensor, context: int, *, compact_queries: bool
) -> torch.Tensor:
    """Keep support keys in every block. Only predictions need the final update."""
    for i, block in enumerate(net.icl):
        if i == 0 and net.context_memory is not None:
            # Queries keep a direct read of the complete labeled set. Deeper
            # layers can only read the compressed, query-independent prefix.
            memory = net.context_memory.expand(rows.size(0), -1, -1)
            receivers = torch.cat((memory, rows[:, context:]), dim=1)
            rows = block(receivers, rows[:, :context], packed=compact_queries)
            context = memory.size(1)
            continue
        if compact_queries and i == len(net.icl) - 1:
            return block(rows[:, context:], rows[:, :context], packed=True)
        rows = block(rows, context=context, packed=compact_queries)
    return rows[:, context:]
