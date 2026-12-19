"""Learn a feature-dependent relative bias for query-to-context attention."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import parameter
from .preprocessing import Packed


def compatibility(x: torch.Tensor, weights: torch.Tensor, context: int) -> torch.Tensor:
    """Negative squared differences up to the query-only offset canceled by softmax.

    x contains one vector for each cell. Factorizing the dot product avoids
    materializing a [head, query, context, feature] tensor.
    """
    query, key = x[context:], x[:context]
    weighted = query[None] * weights[:, None, :, None]
    product = weighted.flatten(2) @ key.flatten(1).T
    norm = weights @ key.square().sum(-1).T
    return 2 * product - norm[:, None]


class RelativeBias(nn.Module):
    """Learn which columns distinguish neighbors, independently for each attention head."""

    def __init__(self, width: int, heads: int, rng: torch.Generator) -> None:
        super().__init__()
        self.selector = parameter((heads, width), rng, 0.1 * width**-0.5)
        self.slope = nn.Parameter(torch.linspace(0.1, 3.0, heads))
        self.log_scale = nn.Parameter(torch.linspace(0.0, 3.8, heads))

    def forward(self, p: Packed, columns: torch.Tensor, agreement: torch.Tensor) -> torch.Tensor:
        c = p.view.context_count
        # The selector reads the labeled context only. Each query supplies
        # its own values but cannot alter another query's scores.
        summary = columns[:, :c].float().mean(1)
        signal = (agreement.clamp_min(0) * (c / 6)).log1p()
        score = F.linear(F.layer_norm(summary, summary.shape[1:]), self.selector).T
        score = score + signal * self.slope[:, None]
        weights = score.softmax(1) * self.log_scale.clamp(-5, 5).exp()[:, None]
        numeric = torch.tanh(0.65 * p.numeric)
        cells = torch.stack((numeric, (p.state == 1).float()), dim=-1)
        bias = compatibility(cells, weights, c)
        # Compare nominal values by equality alone. Keep whole vocabularies,
        # never a name-dependent subset. Larger ones retain the full support
        # channel and do not enter this extra low-cardinality term.
        nominal = [i for i, f in enumerate(p.view.features) if f.kind == "categorical"]
        levels = 16
        for start in range(0, len(nominal), 32):
            idx = nominal[start : start + 32]
            codes = p.category[:, idx]
            valid = (codes >= 3) & (codes[:c].amax(0) < levels + 3)
            groups = (codes - 3).clamp(0, levels - 1)
            tokens = numeric.new_zeros(*groups.shape, levels)
            tokens.scatter_(2, groups[..., None], 1.0)
            bias = bias + compatibility(tokens * valid[..., None], weights[:, idx], c)
        return bias
