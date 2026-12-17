"""Learned attention over features and context rows with an exchangeable class axis."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Linear
from .preprocessing import Packed


def frequency_rank(p: Packed) -> torch.Tensor:
    """Assign the same role to equally frequent classes without relying on column order."""
    if not p.view.classes:
        return p.targets
    counts = F.one_hot(p.targets, 10).sum(0)
    rank = (counts[:, None] > counts[None, :]).sum(0)
    return rank[p.targets]


class SymmetricReadout(nn.Module):
    """Use context labels as attention values and score each class with the same weights."""

    def __init__(self, width: int, heads: int, task: str, rng: torch.Generator) -> None:
        super().__init__()
        self.heads = heads
        self.select = Linear(width, heads, rng)
        # Heads start at different strengths of selectivity. All coefficients are learned.
        self.relevance = nn.Parameter(torch.linspace(0.0, 4.0, heads).square())
        self.query = Linear(4 * width, 4 * width, rng)
        self.key = Linear(4 * width, 4 * width, rng)
        with torch.no_grad():
            self.key.weight.copy_(self.query.weight)
        self.classifier = (
            nn.Sequential(
                Linear(4 * heads + 12, 2 * width, rng),
                nn.GELU(),
                Linear(2 * width, 1, rng),
            )
            if task != "regression"
            else None
        )
        self.regressor = Linear(2 * heads, 4 * width, rng) if task != "classification" else None

    def pool(
        self, features: torch.Tensor, effects: torch.Tensor, agreement: torch.Tensor
    ) -> torch.Tensor:
        score = self.select(features) + agreement[:, None] * self.relevance
        return score.transpose(1, 2).softmax(-1) @ effects

    def attend(self, rows: torch.Tensor, p: Packed) -> torch.Tensor:
        c = p.view.context_count
        labels = F.one_hot(p.targets, 10).float() if p.view.classes else p.targets
        q = self.query(rows[c:]).reshape(-1, self.heads, rows.size(1) // self.heads)
        k = self.key(rows[:c]).reshape(c, self.heads, -1)
        # A query may read all context rows, never any other query.
        values = labels.expand(self.heads, -1, -1)
        return F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), values
        ).transpose(0, 1)

    def forward(
        self, rows: torch.Tensor, grouped: torch.Tensor, p: Packed, head: nn.Sequential
    ) -> torch.Tensor:
        c = p.view.context_count
        row_values = self.attend(rows, p)
        if not p.view.classes:
            if self.regressor is None:
                raise ValueError("missing regression readout")
            signal = torch.cat((grouped, row_values), dim=1).squeeze(-1)
            return head(rows[c:] + self.regressor(signal))
        if self.classifier is None:
            raise ValueError("missing classification readout")
        # No class-specific weights or class order enter this computation. The
        # shared head supplies a per-query latent vector, never a fixed class logit.
        prior = F.one_hot(p.targets, 10).float().mean(0)
        local = (grouped + prior).clamp(0, 1)
        epsilon = 0.5 / c
        signals = torch.cat(
            (local, row_values, (local + epsilon).log(), (row_values + epsilon).log()), dim=1
        ).transpose(1, 2)
        prevalence = torch.stack((prior, (prior + epsilon).log()), dim=-1)
        inputs = torch.cat(
            (
                signals,
                prevalence.expand(len(signals), -1, -1),
                head(rows[c:])[:, None, :].expand(-1, 10, -1),
            ),
            dim=-1,
        )
        return self.classifier(inputs).squeeze(-1)
