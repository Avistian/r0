"""An auxiliary ranking loss for small, explicitly binary CPU experiments only."""

import torch
from torch.nn import functional as F


def per_table(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compare queries within each table using the difference between the two logits.

    Keep the usual cross entropy in the caller. A table with fewer than two
    examples on either side gets no additional gradient. Limit the quadratic
    term to short queries in this local experiment.
    """
    if (
        logits.ndim != 3
        or logits.shape[:2] != labels.shape
        or logits.size(2) != 10
        or not 1 <= logits.size(1) <= 256
        or logits.size(0) == 0
        or not logits.is_floating_point()
        or labels.dtype != torch.long
        or logits.device.type != "cpu"
        or labels.device != logits.device
        or not torch.isfinite(logits).all()
        or not ((labels == 0) | (labels == 1)).all()
    ):
        raise ValueError("expected finite CPU logits and binary labels for short queries")
    score = logits[:, :, 1] - logits[:, :, 0]
    positives = labels.sum(dim=1)
    eligible = (positives >= 2) & (positives <= labels.size(1) - 2)
    pairs = (labels[:, :, None] == 0) & (labels[:, None, :] == 1)
    penalty = F.softplus(score[:, :, None] - score[:, None, :])
    loss = penalty.masked_fill(~pairs, 0).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)
    return torch.where(eligible, loss, 0)
