"""Single-network TabICLv2 backbone. See https://arxiv.org/abs/2602.11139."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from r0.modules.episodes import CompactPredictorView, PredictorView, Target

from .contracts import LearnerConfig, Prediction
from .layers import Linear, parameter
from .preprocessing import Packed, pack
from .tabicl_attention import Block, InducedColumn
from .tabicl_readout import SymmetricReadout, frequency_rank
from .tabicl_relative import RelativeBias
from .tabicl_schedule import TableSchedule, encode_context, encode_rows
from .tabicl_support import SupportEmbedding


@dataclass(frozen=True)
class TabICLv2Config:
    """A fixed three-stage architecture at four scales."""

    task: Literal["classification", "regression", "shared"] = "shared"
    profile: Literal["paper", "medium", "small", "cpu"] = "paper"

    encoding: Literal[
        "rank", "support", "pairs", "symmetric", "equivariant", "equivariant-pairs", "relative"
    ] = "rank"
    v2_layout: bool = False

    def __post_init__(self) -> None:
        if type(self.v2_layout) is not bool or (self.v2_layout and self.encoding != "rank"):
            raise ValueError("the released layout requires the original feature path")
        if self.encoding not in (
            "rank",
            "support",
            "pairs",
            "symmetric",
            "equivariant",
            "equivariant-pairs",
            "relative",
        ):
            raise ValueError("unknown feature encoding")
        if self.task not in ("classification", "regression", "shared") or self.profile not in (
            "paper",
            "medium",
            "small",
            "cpu",
        ):
            raise ValueError("unknown TabICLv2 task or profile")

    @property
    def dimensions(self) -> tuple[int, int, int, int, int, int]:
        # Cell width, heads, inducing states, column layers, row layers, ICL layers.
        return {
            "cpu": (16, 2, 8, 1, 1, 2),
            "small": (48, 4, 32, 2, 2, 4),
            "medium": (80, 8, 64, 2, 2, 8),
            "paper": (128, 8, 128, 3, 3, 12),
        }[self.profile]


class LabelProjection(Linear):
    """A lookup with an additional shared bias, including for the ICL target embedding."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.weight.T) + self.bias


class TaskLayers(nn.Module):
    def __init__(
        self, d: int, regression: bool, rng: torch.Generator, *, v2_layout: bool = False
    ) -> None:
        super().__init__()
        inputs, outputs = (1, 999) if regression else (10, 10)
        if regression:
            self.early: nn.Module = Linear(inputs, d, rng)
            self.late: nn.Module = Linear(inputs, 4 * d, rng)
        elif v2_layout:
            self.early = LabelProjection(inputs, d, rng)
            self.late = LabelProjection(inputs, 4 * d, rng)
        else:
            self.early = nn.Embedding(inputs, d, _weight=parameter((inputs, d), rng, 0.2))
            self.late = nn.Embedding(inputs, 4 * d, _weight=parameter((inputs, 4 * d), rng, 0.2))
        self.head = nn.Sequential(Linear(4 * d, 8 * d, rng), nn.GELU(), Linear(8 * d, outputs, rng))


class TabICLv2(nn.Module):
    """All predictions go through column, row and in-context transformers."""

    def __init__(self, config: TabICLv2Config, *, rng: torch.Generator) -> None:
        super().__init__()
        if rng.device.type != "cpu":
            raise ValueError("use a CPU initialization generator")
        self.config = config
        d, heads, states, cols, rows, icl = config.dimensions
        bias = config.task != "regression"
        self.packing = LearnerConfig.a100(scale="small", max_features=512)
        self.group = Linear(3, d, rng)
        self.column = nn.ModuleList(InducedColumn(d, heads, states, bias, rng) for _ in range(cols))
        self.cls = parameter((4, d), rng)
        self.reflect = config.encoding in ("equivariant", "equivariant-pairs", "relative")
        symmetric = config.encoding == "symmetric" or self.reflect
        self.row = nn.ModuleList(
            Block(d, heads, bias, rng, rotary=not symmetric, v2_layout=config.v2_layout)
            for _ in range(rows)
        )
        self.icl = nn.ModuleList(Block(4 * d, heads, bias, rng, scalable=True) for _ in range(icl))
        self.row_norm = nn.LayerNorm(d, bias=bias)
        self.final_norm = nn.LayerNorm(4 * d, bias=bias)
        self.classification = (
            TaskLayers(d, False, rng, v2_layout=config.v2_layout)
            if config.task != "regression"
            else None
        )
        self.regression = TaskLayers(d, True, rng) if config.task != "classification" else None

        # Allocate after all shared weights to preserve matched initialization.
        self.support = (
            SupportEmbedding(
                d, rng, pairs=config.encoding in ("pairs", "equivariant-pairs", "relative")
            )
            if config.encoding != "rank"
            else None
        )

        self.readout = (
            SymmetricReadout(d, heads, config.task, rng, reflect=self.reflect)
            if symmetric
            else None
        )
        self.relative = RelativeBias(d, heads, rng) if config.encoding == "relative" else None
        if config.v2_layout:
            self._initialize_v2(rng)

    @torch.no_grad()
    def _initialize_v2(self, rng: torch.Generator) -> None:
        """Use standard linear and attention scales with nonzero residual projections."""
        for module in self.modules():
            if isinstance(module, Linear):
                limit = module.weight.shape[1] ** -0.5
                module.weight.uniform_(-limit, limit, generator=rng)
                module.bias.uniform_(-limit, limit, generator=rng)
        for block in self.modules():
            if isinstance(block, Block):
                # Xavier uniform on a projection with three stacked output matrices.
                width = block.q.weight.shape[1]
                bound = (1.5 / width) ** 0.5
                for projection in (block.q, block.k, block.v):
                    projection.weight.uniform_(-bound, bound, generator=rng)
                    projection.bias.zero_()
                block.out.bias.zero_()
                if block.scale is not None:
                    gate = block.scale.gate[-1]
                    assert isinstance(gate, Linear)
                    gate.weight.zero_()
                    gate.bias.zero_()

    def _values(self, p: Packed) -> torch.Tensor:
        if self.support is not None:
            # Nominal columns have no numeric magnitude or lexical ordering.
            return p.numeric.clamp(-10, 10)
        c = p.view.context_count
        # Context-ranked categorical codes are standardized only on observed context.
        # Missing, rare and unseen categories use the neutral value.
        observed = p.category >= 3
        codes = p.category.float()
        count = observed[:c].sum(0).clamp_min(1)
        center = (codes[:c] * observed[:c]).sum(0) / count
        diff = (codes - center) * observed
        std = (diff[:c].square().sum(0) / count).clamp_min(1e-6).sqrt()
        return torch.where(p.kinds == 3, diff / std, p.numeric).clamp(-10, 10)

    def _cpu_columns(self, groups: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Evaluate independent columns in small batches without storing all activations."""
        rows, features = groups.shape[:2]
        size = max(1, 32768 // rows)
        outputs = labels.new_empty((features, rows, labels.shape[-1]))
        for start in range(0, features, size):
            batch = self.group(groups[:, start : start + size]).transpose(0, 1)
            batch[:, : len(labels)] += labels
            for block in self.column:
                batch = block(batch, len(labels))
            outputs[start : start + size].copy_(batch)
        return outputs

    def _groups(self, values: torch.Tensor) -> torch.Tensor:
        # Wrap around the end of one table, never into its neighbour.
        shifts = (1, 2, 4) if self.config.v2_layout else (0, 1, 3)
        return torch.stack([values.roll(-i, 1) for i in shifts], -1)

    def _row_tokens(self, cells: torch.Tensor) -> torch.Tensor:
        tokens = torch.cat((self.cls.expand(len(cells), -1, -1), cells), 1)
        for block in self.row:
            tokens = block(tokens)
        return tokens

    def _encode(
        self, p: Packed, layers: TaskLayers
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        c = p.view.context_count
        values = self._values(p)
        symmetric = self.readout is not None
        if symmetric:
            grouped = torch.stack((values, values.abs(), values.clamp(-1, 1)), dim=-1)
        else:
            grouped = self._groups(values)
        extra = None
        roles = frequency_rank(p) if symmetric else p.targets
        if self.reflect and not p.view.classes:
            roles = roles.abs()
        if (
            self.config.v2_layout
            and not torch.is_grad_enabled()
            and values.device.type == "cpu"
            and values.numel() > 32768
        ):
            columns = self._cpu_columns(grouped, layers.early(roles))
        else:
            cells = self.group(grouped)
            if self.support is not None:
                summary, extra = self.support(p, symmetric=symmetric, reflect=self.reflect)
                cells = cells + summary
            cells = torch.cat((cells[:c] + layers.early(roles)[:, None], cells[c:]), 0)
            columns = cells.transpose(0, 1)
            for block in self.column:
                columns = block(columns, c)
        bias = (
            self.relative(p, columns, extra[1])
            if self.relative is not None and extra is not None
            else None
        )
        # Each batch item here is a row. RoPE is never applied to the ordering of rows.
        parts: list[torch.Tensor] = []
        pooled: list[torch.Tensor] = []
        start = 0
        chunk = max(1, 16384 // (columns.size(0) + 4))
        for cells_in_row in torch.split(columns.transpose(0, 1), chunk):
            tokens = self._row_tokens(cells_in_row)
            parts.append(self.row_norm(tokens[:, :4]).flatten(1))
            end = start + len(tokens)
            if self.readout is not None and extra is not None and end > c:
                effects, agreement = extra
                query = tokens[max(0, c - start) :, 4:]
                sl = slice(max(0, start - c), end - c)
                pooled.append(self.readout.pool(query, effects[sl], agreement))
            start = end
        rows = torch.cat(parts)
        rows = torch.cat((rows[:c] + layers.late(roles), rows[c:]))
        rows = rows.unsqueeze(0)
        for block in self.icl:
            rows = block(rows, context=c)
        if self.readout is not None:
            return self.final_norm(rows[0]), torch.cat(pooled), bias
        return self.final_norm(rows[0, c:]), None, None

    def encode(self, p: Packed, layers: TaskLayers) -> torch.Tensor:
        """Return the query embeddings before the task-specific decoder."""
        rows, pooled, _ = self._encode(p, layers)
        return rows if pooled is None else rows[p.view.context_count :]

    def _table_rows(self, columns: torch.Tensor, row_tokens: int) -> torch.Tensor:
        """Only batch row attention over tables of the same width, with no padding."""
        widths, rows = columns.shape[:2]
        chunk = max(1, row_tokens // (widths + 4))
        outputs = [
            self.row_norm(self._row_tokens(x)[:, :4]).flatten(1)
            for x in torch.split(columns.transpose(0, 1), chunk)
        ]
        return torch.cat(outputs).reshape(rows, -1)

    def forward_tables(
        self, views: Sequence[PredictorView | CompactPredictorView]
    ) -> tuple[Prediction, ...]:
        """Process independent v2 training examples with a common task family and row split."""
        if not self.config.v2_layout or not views:
            raise ValueError("expected a nonempty v2 table batch")
        n = views[0].row_count
        c = views[0].context_count
        classification = bool(views[0].classes)
        layers = self.classification if classification else self.regression
        if layers is None or any(
            v.row_count != n
            or v.context_count != c
            or bool(v.classes) != classification
            or len(v.classes) > 10
            for v in views
        ):
            raise ValueError("incompatible task or row split in table batch")
        packed = [pack(v, self.packing, self.cls.device) for v in views]
        values = [self._values(p) for p in packed]
        targets = torch.stack([p.targets for p in packed])
        raw = self._table_logits(values, targets, layers)
        return tuple(self._decode(p, x) for p, x in zip(packed, raw, strict=True))

    def forward_prepared_tables(
        self,
        values: torch.Tensor,
        support: torch.Tensor,
        *,
        row_tokens: int = 16384,
        schedule: TableSchedule | None = None,
    ) -> torch.Tensor:
        """Consume v2 rank inputs [batch, rows, columns] and support [batch, context].

        Return raw logits or quantiles for the loss. Integer labels select the
        classification head. Float32 labels are already context-normalized.
        Only the loss function needs query targets and the regression scale.
        The row token budget only affects how many independent rows run together.
        """
        if (
            not self.config.v2_layout
            or type(row_tokens) is not int
            or row_tokens < 1
            or values.ndim != 3
            or support.ndim != 2
            or values.shape[0] != support.shape[0]
            or values.shape[0] == 0
            or not 1 <= values.shape[2] <= 512
            or not 0 < support.shape[1] < values.shape[1]
            or values.dtype != torch.float32
            or support.dtype not in (torch.int64, torch.float32)
            or support.device != values.device
            or values.device != self.cls.device
        ):
            raise ValueError("invalid prepared v2 table batch")
        classification = support.dtype == torch.int64
        layers = self.classification if classification else self.regression
        if layers is None:
            raise ValueError("missing task head for prepared tables")
        if classification and bool(((support < 0) | (support >= 10)).any()):
            raise ValueError("invalid prepared class")
        targets = support if classification else support.unsqueeze(-1)
        if schedule is not None:
            if row_tokens != 16384:
                raise ValueError("select one prepared table schedule")
            groups = self._groups(values.flatten(0, 1)).reshape(*values.shape, 3)
            rows = encode_rows(self, groups, layers.early(targets), schedule)
            return self._finish_rows(
                rows, targets, layers, compact_queries=schedule.compact_queries
            )
        return self._table_logits(values.unbind(), targets, layers, row_tokens=row_tokens)

    def _table_logits(
        self,
        values: Sequence[torch.Tensor],
        targets: torch.Tensor,
        layers: TaskLayers,
        *,
        row_tokens: int = 16384,
    ) -> torch.Tensor:
        n, c = values[0].shape[0], targets.shape[1]
        widths = [v.shape[1] for v in values]
        groups = torch.cat([self._groups(v) for v in values], 1)
        labels = layers.early(targets)
        cells = self.group(groups)
        support = torch.cat(
            [
                x + y[:, None]
                for x, y in zip(torch.split(cells[:c], widths, 1), labels, strict=True)
            ],
            1,
        )
        # Induced attention treats columns as batch elements. Reconstruct the
        # table boundary before attention across features can mix information.
        columns = torch.cat((support, cells[c:])).transpose(0, 1)
        for block in self.column:
            columns = block(columns, c)
        by_width: dict[int, list[int]] = {}
        for index, width in enumerate(widths):
            by_width.setdefault(width, []).append(index)
        pieces = torch.split(columns, widths)
        encoded: dict[int, torch.Tensor] = {}
        for indices in by_width.values():
            items = [pieces[i] for i in indices]
            merged = items[0] if len(items) == 1 else torch.cat(items, dim=1)
            encoded.update(
                zip(indices, torch.split(self._table_rows(merged, row_tokens), n), strict=True)
            )
        rows = torch.stack([encoded[i] for i in range(len(values))])
        return self._finish_rows(rows, targets, layers)

    def _finish_rows(
        self,
        rows: torch.Tensor,
        targets: torch.Tensor,
        layers: TaskLayers,
        *,
        compact_queries: bool = False,
    ) -> torch.Tensor:
        c = targets.size(1)
        rows = torch.cat((rows[:, :c] + layers.late(targets), rows[:, c:]), dim=1)
        predictions = encode_context(self, rows, c, compact_queries=compact_queries)
        raw = layers.head(self.final_norm(predictions)).float()
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("nonfinite TabICLv2 output")
        return raw

    def forward(self, view: PredictorView | CompactPredictorView) -> Prediction:
        p = pack(view, self.packing, self.cls.device, all_categories=self.support is not None)
        if len(view.classes) > 10:
            raise ValueError("the direct classification head supports at most ten classes")
        layers = self.classification if view.classes else self.regression
        if layers is None:
            raise ValueError("task is incompatible with this checkpoint")
        rows, pooled, bias = self._encode(p, layers)
        if self.readout is not None and pooled is not None:
            raw = self.readout(rows, pooled, p, layers.head, bias).float()
        else:
            raw = layers.head(rows).float()
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("nonfinite TabICLv2 output")
        return self._decode(p, raw)

    @staticmethod
    def _decode(p: Packed, raw: torch.Tensor) -> Prediction:
        view = p.view
        if view.classes:
            probabilities = raw[:, : len(view.classes)].softmax(-1)
            return Prediction(view.query_ids, view.classes, probabilities, raw)
        decoded = raw.double() * p.scale + p.location
        return Prediction(
            view.query_ids,
            (),
            decoded.mean(-1, keepdim=True),
            raw,
            decoded.sort(-1).values,
            tuple(i / 1000 for i in range(1, 1000)),
            p.location,
            p.scale,
        )


def tabicl_loss(prediction: Prediction, targets: tuple[Target, ...]) -> torch.Tensor:
    """Cross-entropy or summed pinball over the original unsorted quantile channels."""
    if len(targets) != len(prediction.query_ids):
        raise ValueError("one target per query is required")
    raw = prediction.raw
    if prediction.classes:
        truth = torch.tensor([prediction.classes.index(str(v)) for v in targets], device=raw.device)
        return F.cross_entropy(raw[:, : len(prediction.classes)], truth)
    truth = torch.tensor(targets, dtype=torch.float64, device=raw.device)
    normalized = ((truth - prediction.target_location) / prediction.target_scale).float()
    diff = normalized[:, None] - raw
    levels = raw.new_tensor(prediction.levels)
    return torch.maximum(levels * diff, (levels - 1) * diff).sum(-1).mean()
