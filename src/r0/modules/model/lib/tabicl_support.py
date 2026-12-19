"""Context-only features for the optional support encoder of the three-stage model."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Linear
from .preprocessing import Packed
from .tabicl_pairs import BINS, SPAN, partners


def group_ids(p: Packed) -> torch.Tensor:
    """Context mid-ranks for numeric cells. Equality alone identifies a nominal group."""
    c = p.view.context_count
    values = p.numeric.T.contiguous()
    present = p.state[:c].T == 0
    observed = values[:, :c].masked_fill(~present, torch.inf).sort(dim=1).values
    left = torch.searchsorted(observed, values)
    right = torch.searchsorted(observed, values, right=True)
    size = present.sum(1, keepdim=True).clamp_min(1)
    groups = torch.div((left + right) * BINS, 2 * size, rounding_mode="floor")
    # Keep the packer's codes for missing (0) and unknown (1) separate.
    numeric = (groups.T.clamp_max(BINS - 1) + 3).masked_fill(p.state == 1, 0)
    return torch.where(p.kinds == 3, p.category, numeric.masked_fill(p.state == 2, 1))


def peers(
    groups: torch.Tensor, response: torch.Tensor, *, span: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group means excluding the receiving row itself. Only context rows supply values."""
    c, f = len(response), groups.size(1)
    # IDs come from context alone. Every feature has its own vocabulary.
    stride = span if span is not None else max(c, BINS) + 3
    index = groups + torch.arange(f, device=groups.device) * stride
    values = torch.cat((response.new_ones(c, 1), response), dim=1)
    keys = index[:c].flatten()
    sums = response.new_zeros(f * stride, values.size(1))
    sums.index_add_(0, keys, values[:, None].expand(-1, f, -1).flatten(0, 1))
    other = sums[index]
    other[:c] -= values[:, None]
    counts = other[..., 0]
    means = other[..., 1:] / counts.clamp_min(1).unsqueeze(-1)
    return means.masked_fill((counts == 0).unsqueeze(-1), 0.0), counts


class SupportEmbedding(nn.Module):
    """Project local label distributions and their context agreement into feature tokens."""

    def __init__(self, width: int, rng: torch.Generator, *, pairs: bool) -> None:
        super().__init__()
        # Ten class coordinates and one standardized regression coordinate.
        self.local = Linear(11, width, rng)
        self.reliable = Linear(11, width, rng)
        self.meta = Linear(5, width, rng)
        # Trainable logit for the extra group. Initially favor pairs only when
        # they reduce held-out context error appreciably.
        self.gate = nn.Parameter(torch.tensor([10.0, -3.0])) if pairs else None

    def forward(
        self, p: Packed, *, symmetric: bool = False, reflect: bool = False
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        c = p.view.context_count
        regression = p.view.task_type == "regression"
        y = p.targets.float() if regression else F.one_hot(p.targets, 10).float()
        centered = y - y.mean(0)
        energy = centered.square().sum().clamp_min(1.0e-6)
        ids = group_ids(p)
        cross = (
            partners(p, ids, centered, require_unique=symmetric) if self.gate is not None else None
        )
        outputs: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        reliability: list[torch.Tensor] = []
        # Bound group summaries by chunking independent features. No row-pair matrix.
        chunk = max(1, 131072 // len(ids))
        for start in range(0, ids.size(1), chunk):
            sl = slice(start, start + chunk)
            groups = ids[:, sl]
            effect, count = peers(groups, centered)
            if self.gate is not None and cross is not None:
                keys, eligible = cross
                paired, size = peers(keys[:, sl], centered, span=SPAN * SPAN)
                paired = torch.where((size > 0)[..., None], paired, effect)
                truth = centered[:, None]
                base_error = (truth - effect[:c]).square().sum((0, 2))
                pair_error = (truth - paired[:c]).square().sum((0, 2))
                gain = (base_error - pair_error) / energy
                weight = torch.sigmoid(self.gate[0] * gain + self.gate[1]) * eligible[sl]
                effect = torch.lerp(effect, paired, weight[None, :, None])
            agreement = (centered[:, None] * effect[:c]).sum((0, 2)) / energy
            effect = effect.clamp(-10, 10)
            if symmetric:
                values.append(effect[c:])
                reliability.append(agreement)
            if symmetric and not regression:
                # The backbone can see the shape of the distribution and the
                # mass of each labeled row's own class, without a class index.
                indices = p.targets[:, None, None].expand(-1, groups.size(1), 1)
                own = effect[:c].gather(-1, indices)
                alignment = F.pad(own, (0, 0, 0, 0, 0, len(groups) - c))
                effect = torch.cat((effect.sort(dim=-1).values, alignment), dim=-1)
            elif regression and reflect:
                alignment = centered[:, None] * effect[:c]
                alignment = F.pad(alignment, (0, 0, 0, 0, 0, len(groups) - c))
                effect = F.pad(torch.cat((alignment.clamp(-10, 10), effect.abs()), dim=-1), (9, 0))
            else:
                effect = F.pad(effect, (10, 0) if regression else (0, 1))
            meta = torch.stack(
                (
                    (p.kinds[sl] == 3).expand_as(count).float(),
                    (groups == 0).float(),
                    (groups == 1).float(),
                    count.log1p() / math.log1p(c),
                    agreement.expand_as(count),
                ),
                dim=-1,
            )
            outputs.append(
                self.local(effect)
                + self.reliable(effect) * agreement[None, :, None]
                + self.meta(meta)
            )
        extra = (torch.cat(values, dim=1), torch.cat(reliability)) if symmetric else None
        return torch.cat(outputs, dim=1), extra
