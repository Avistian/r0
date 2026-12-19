"""Learned attention over features and context rows with an exchangeable class axis."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Linear, parameter
from .preprocessing import Packed


def frequency_rank(p: Packed) -> torch.Tensor:
    """Assign the same role to equally frequent classes without relying on column order."""
    if not p.view.classes:
        return p.targets
    counts = F.one_hot(p.targets, 10).sum(0)
    rank = (counts[:, None] > counts[None, :]).sum(0)
    return rank[p.targets]


class ReflectedQuantiles(nn.Module):
    """Tie opposite tails so negating all support labels reverses the distribution."""

    def __init__(self, width: int, heads: int, rng: torch.Generator) -> None:
        super().__init__()
        self.location = Linear(4 * width, 2 * heads, rng)
        self.shape = parameter((500, 2 * heads), rng, (2 * heads) ** -0.5)
        with torch.no_grad():
            self.location.weight.mul_(0.05)
            self.location.bias.fill_(1.0 / (2 * heads))

    def forward(
        self, hidden: torch.Tensor, signal: torch.Tensor, head: nn.Sequential
    ) -> torch.Tensor:
        # The transformer states and spreads are unchanged by a sign reversal.
        # Only the attention values change sign. The conditional location and
        # each pair's midpoint are odd functions of those values.
        raw = head(hidden)
        location = (self.location(hidden) * signal).sum(-1, keepdim=True)
        midpoint = location + torch.tanh(raw[:, :500]) * F.linear(signal, self.shape)
        spread = F.softplus(raw[:, 500:])
        below = midpoint[:, 1:] - spread
        above = (midpoint[:, 1:] + spread).flip(1)
        return torch.cat((below, midpoint[:, :1], above), dim=1)


class SymmetricReadout(nn.Module):
    """Use context labels as attention values and score each class with the same weights."""

    def __init__(
        self, width: int, heads: int, task: str, rng: torch.Generator, *, reflect: bool
    ) -> None:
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
        regression = task != "classification"
        self.regressor = Linear(2 * heads, 4 * width, rng) if regression and not reflect else None
        self.quantiles = ReflectedQuantiles(width, heads, rng) if regression and reflect else None

    def pool(
        self, features: torch.Tensor, effects: torch.Tensor, agreement: torch.Tensor
    ) -> torch.Tensor:
        score = self.select(features) + agreement[:, None] * self.relevance
        return score.transpose(1, 2).softmax(-1) @ effects

    def attend(self, rows: torch.Tensor, p: Packed, bias: torch.Tensor | None) -> torch.Tensor:
        c = p.view.context_count
        labels = F.one_hot(p.targets, 10).float() if p.view.classes else p.targets
        q = self.query(rows[c:]).reshape(-1, self.heads, rows.size(1) // self.heads)
        k = self.key(rows[:c]).reshape(c, self.heads, -1)
        # A query may read all context rows, never any other query.
        values = labels.expand(self.heads, -1, -1)
        return F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), values, attn_mask=bias
        ).transpose(0, 1)

    def forward(
        self,
        rows: torch.Tensor,
        grouped: torch.Tensor,
        p: Packed,
        head: nn.Sequential,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = p.view.context_count
        row_values = self.attend(rows, p, bias)
        if not p.view.classes:
            signal = torch.cat((grouped, row_values), dim=1).squeeze(-1)
            if self.quantiles is not None:
                return self.quantiles(rows[c:], signal, head)
            if self.regressor is None:
                raise ValueError("missing regression readout")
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
