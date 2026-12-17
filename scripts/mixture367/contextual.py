"""Query-conditioned context attention for synthetic pretraining and table inference."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from r0.modules import model
from r0.modules.model.lib.layers import Linear

ARCHITECTURES = ("query", "cell", "axial", "joint")
BINS = 35


def context_statistics(p, labels):
    """Fit all summaries on context only. Each feature has its own bin vocabulary."""
    c = len(labels)
    x = p.numeric.clamp(-5, 5)
    f = x.size(1)
    categorical = p.kinds == 3
    missing = p.state != 0
    bins = torch.where(categorical, p.category, (x * 4 + 16).long().clamp(0, 31) + 3)
    bins = bins.masked_fill(missing, 0)
    # Summing class vectors by bin avoids a query x context x column tensor.
    index = bins + torch.arange(f, device=x.device) * BINS
    count = x.new_zeros(f * BINS).scatter_add_(0, index[:c].flatten(), x.new_ones(c * f))
    response = labels - labels.mean(0)
    response = response / response.square().sum(1).mean().clamp_min(1e-6).sqrt()
    sums = x.new_zeros(f, BINS, labels.size(1))
    for j in range(f):
        sums[j].index_add_(0, bins[:c, j], response)
    count = count.reshape(f, BINS)
    effect = sums.norm(dim=-1) / (count + 5)
    evidence = (effect.square() * count).sum(1) / c
    signal = (evidence - (count > 0).sum(1) / c).clamp_min(0).sqrt()
    signed = torch.where(categorical, (p.category == 3).float(), (x > 0).float())
    signed = signed.masked_fill(missing, 0)
    signed = signed - signed[:c].mean(0)
    signed = (signed / signed[:c].square().mean(0).clamp_min(0.01).sqrt()).clamp(-3, 3)
    linear = (x[:c].T @ response / c).norm(dim=1)
    marginal = signed[:c].T @ response / c
    shared = torch.stack(
        [
            signal,
            torch.log1p(c * signal.square()),
            linear,
            marginal.norm(dim=1),
            categorical.float(),
            missing[:c].float().mean(0),
            x.new_full((f,), math.log(f)),
            x.new_full((f,), float(labels.size(1) == 1)),
        ],
        -1,
    )
    return x, signed, bins, count, effect, shared, response, marginal


def interaction_bias(sign, response, marginal):
    """Label association of feature products, including pairs with weak marginals."""
    c, f = sign.shape
    # Chunk the class axis for wide multiclass contexts.
    strength = sign.new_zeros(f, f)
    agreement = sign.new_zeros(f, f)
    batch = max(1, 2097152 // (c * f))
    for y, m in zip(response.T.split(batch), marginal.T.split(batch), strict=True):
        cross = ((y[:, :, None] * sign).transpose(1, 2) @ sign) / c
        strength += cross.square().sum(0)
        agreement += (cross * m.unsqueeze(-1)).sum(0)
    strength.fill_diagonal_(0)
    pair = (strength.sqrt() - 3 / math.sqrt(c)).clamp_min(0)
    return pair, marginal @ marginal.T, agreement


class ContextualLearner(nn.Module):
    """Shared model across table shapes, feature orders, class vocabularies and tasks."""

    def __init__(self, variant="axial", seed=36701, width=24):
        super().__init__()
        if variant not in ARCHITECTURES:
            raise ValueError("unrecognized context architecture")
        self.variant = variant
        self.width = width
        self.config = model.LearnerConfig.a100(scale="small", max_features=512)
        rng = torch.Generator().manual_seed(seed)
        self.project = Linear(12 if variant not in ("axial", "joint") else 15, width, rng)
        if variant in ("axial", "joint"):
            self.qkv = Linear(width, width * 3, rng)
            self.mix = Linear(width, width, rng)
            self.row_scale = nn.Parameter(torch.tensor(0.0))
            self.interaction_scale = nn.Parameter(torch.tensor(2.0))
        if variant == "joint":
            self.pair_scale = nn.Parameter(torch.tensor([2.0, 4.0]))
        self.output = Linear(width, 1 if variant == "query" else 4, rng)
        with torch.no_grad():
            self.output.weight.mul_(0.1)
            if variant != "query":
                self.output.bias[1:] = -1.5

    def column_attention(self, bins, count, effects, kinds):
        # Exact grouped attention over context rows. Rows in a bin share a key.
        # The log count recovers the mass of all identical keys.
        idx = torch.arange(BINS, device=count.device)
        delta = (idx[:, None] - idx[None, :]).abs().float()
        penalty = torch.where(
            (kinds == 3)[:, None, None] | (idx[:, None] < 3) | (idx[None, :] < 3),
            (delta > 0).float() * 12,
            delta.square(),
        )
        score = count.log()[:, None, :] - penalty * self.row_scale.clamp(-3, 3).exp()
        smooth = (score.softmax(-1) @ effects.unsqueeze(2)).squeeze(2)
        return smooth.gather(1, bins.T).T

    def query_tokens(self, qx, qs, qb, count, effects, shared, kinds, interaction):
        n = len(qx)
        support = count.gather(1, qb.T).T
        local = effects.gather(1, qb.T).T
        features = [
            shared.expand(n, -1, -1),
            torch.stack([qx.abs(), qs.abs(), local, support.log1p() / 10], -1),
        ]
        if interaction is not None:
            pair, relation, _ = interaction
            smooth = self.column_attention(qb, count, effects, kinds)
            features.append(
                torch.stack([smooth, pair.amax(1).expand(n, -1), (qs @ pair.T).abs()], -1)
            )
        tokens = F.gelu(self.project(torch.cat(features, -1)))
        if interaction is not None:
            q, k, v = self.qkv(tokens).chunk(3, -1)
            scale = self.interaction_scale.clamp(0, 4).exp()
            score = q @ k.transpose(1, 2) / math.sqrt(self.width)
            score = score + scale * (pair + relation * qs.unsqueeze(1) * qs.unsqueeze(2))
            tokens = tokens + self.mix(score.softmax(-1) @ v)
        return self.output(F.layer_norm(tokens, (self.width,))).clamp(-7, 5)

    def attention(self, p, labels):
        c = len(labels)
        x, sign, bins, count, effect, shared, response, marginal = context_statistics(p, labels)
        f = x.size(1)
        pair = (
            interaction_bias(sign[:c], response, marginal)
            if self.variant in ("axial", "joint")
            else None
        )
        cat = p.kinds == 3
        # Exact categorical matches replace random low-dimensional category codes.
        categorical = bins[:, cat]
        # Bound the match features on wide panels. Avoid materializing an
        # int64 one-hot representation for every row and every category.
        group = max(1, 4194304 // (len(x) * BINS))
        cat_groups = categorical.split(group, dim=1) if categorical.size(1) else ()
        bases = [x]
        if self.variant != "query":
            bases.extend([torch.tanh(x * 2), sign, (p.state != 0).float()])
        keys = torch.stack(bases, -1)
        penalty = keys[:c].square().flatten(1).T * 0.5
        outputs = []
        chunk = max(1, min(2097152 // c, 1048576 // (f * f)))
        for start in range(c, len(x), chunk):
            sl = slice(start, start + chunk)
            logits = self.query_tokens(
                x[sl], sign[sl], bins[sl], count, effect, shared, p.kinds, pair
            )
            weights = logits.exp() * (2 / math.sqrt(f))
            if self.variant == "joint":
                # A pair can be predictive even when neither column is. For each
                # feature use its strongest partner to condition the match on
                # the query. Average tied partners to preserve permutation symmetry.
                strength, _, agreement = pair
                peak = strength.amax(1, keepdim=True)
                winners = (strength == peak).float()
                signed = agreement * winners / winners.sum(1, keepdim=True)
                modulation = (1 + sign[sl] @ signed.T * 3).clamp(0, 2)
                bonus = (
                    peak.T.square() * modulation * self.pair_scale.exp().clamp_max(100)[cat.long()]
                )
                weights = weights + torch.stack(
                    [bonus * cat, torch.zeros_like(bonus), bonus * ~cat, torch.zeros_like(bonus)],
                    -1,
                )
            score = (keys[sl] * weights).flatten(1) @ keys[:c].flatten(1).T
            score = score - weights.flatten(1) @ penalty
            for i, group_bins in enumerate(cat_groups):
                codes = x.new_zeros(*group_bins.shape, BINS)
                codes.scatter_(2, group_bins.unsqueeze(-1), 1.0)
                w = weights[:, cat, :1][:, i * group : (i + 1) * group]
                score = score + (codes[sl] * w).flatten(1) @ codes[:c].flatten(1).T
            outputs.append(score.softmax(-1) @ labels)
        return torch.cat(outputs)

    def forward(self, view):
        p = model.pack_input(view, self.config, self.output.weight.device)
        regression = view.task_type == "regression"
        labels = (
            p.targets.float() if regression else F.one_hot(p.targets, len(view.classes)).float()
        )
        base = self.attention(p, labels)
        if regression:
            return model.Prediction(
                view.query_ids,
                (),
                base.double() * p.scale + p.location,
                base,
                target_location=p.location,
                target_scale=p.scale,
            )
        logits = (base + 1 / (len(labels) * self.config.max_classes)).log()
        return model.Prediction(view.query_ids, view.classes, logits.softmax(-1), logits)
