"""Find a complementary column from labeled context without a row-pair attention matrix."""

import torch

from .preprocessing import Packed

# Nominal partners use a complete one-hot representation up to eight levels.
# Larger vocabularies keep their full single-column support channel.
BINS = 16
LEVELS = 8
SPAN = LEVELS + 3


def partners(
    p: Packed, ids: torch.Tensor, response: torch.Tensor, *, require_unique: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """A cross-moment of two features and the centered target detects pure interactions."""
    c, f = len(response), ids.size(1)
    numeric = p.kinds != 3
    ordinal = ids[:c].float() - (3 + (BINS - 1) / 2)
    ordinal = ordinal.masked_fill((ids[:c] < 3) | ~numeric, 0)
    components = ordinal - ordinal.mean(0)
    components = components / components.square().mean(0).clamp_min(0.01).sqrt()
    parent = torch.arange(f, device=ids.device)
    categorical = [i for i, feature in enumerate(p.view.features) if feature.kind == "categorical"]
    if categorical:
        # Only the full subspace matters. Renaming levels permutes its basis.
        cat = ids[:c, categorical]
        enabled = cat.amax(0) < SPAN
        code = (cat - 2).clamp(0, LEVELS)
        contrasts = components.new_zeros(*code.shape, LEVELS + 1)
        contrasts.scatter_(2, code[..., None], 1.0)
        contrasts = contrasts - contrasts.mean(0)
        norm = contrasts.square().sum(-1).mean(0).clamp_min(0.01).sqrt()
        contrasts = contrasts * (enabled / norm)[None, :, None]
        components = torch.cat((components, contrasts.flatten(1)), dim=1)
        parent = torch.cat((parent, parent[categorical].repeat_interleave(LEVELS + 1)))
    # Reduce over labels and category directions before selecting a partner.
    # Work in blocks to avoid an extra dense tensor per class.
    strength = response.new_zeros(f, f)
    n = len(p.view.classes) or 1
    for start in range(0, len(parent), 256):
        block = components[:, start : start + 256]
        values = response.new_zeros(block.size(1), len(parent))
        for label in response[:, :n].T:
            gram = (block * label[:, None]).T @ components
            values.addcmul_(gram, gram)
        reduced = response.new_zeros(block.size(1), f)
        reduced.index_add_(1, parent, values)
        strength.index_add_(0, parent[start : start + len(reduced)], reduced)
    strength.fill_diagonal_(0)
    best, other = strength.max(1)
    # Use quartiles for the interaction table, leaving sparse regions to the single feature.
    rank = torch.div(ids - 3, BINS // 4, rounding_mode="floor") + 3
    key = torch.where(numeric & (ids >= 3), rank, ids).clamp_max(SPAN - 1)
    pairs = key * SPAN + key[:, other]
    enabled = best > 0
    if require_unique and f > 1:
        # Argmax alone would break a tie by column position. Use the marginal
        # channel if two candidates have indistinguishable cross-moments.
        runner_up = strength.topk(2, dim=1).values[:, 1]
        enabled = enabled & ~torch.isclose(best, runner_up, rtol=1.0e-5, atol=1.0e-6)
    return pairs, enabled
