"""Experimental single-table attention for the offline #367 architecture screen."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from r0.modules import model
from r0.modules.episodes import CompactPredictorView, PredictorView
from r0.modules.model.lib.layers import AttentionBlock, Linear

VARIANTS = ("kernel", "temperature", "feature", "transformer")


class SimilarityLearner(nn.Module):
    """Learn a positive diagonal metric from labeled context only.

    The transformer operates on feature summaries. Each query retains its own
    standardized cells through the final attention over labeled context rows.
    """

    def __init__(self, variant, seed):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("unknown similarity variant")
        self.variant = variant
        self.config = model.LearnerConfig.a100(scale="small", max_features=512)
        codes = torch.randn(
            (self.config.category_capacity + 3, 4), generator=torch.Generator().manual_seed(367)
        )
        codes[:3].zero_()
        self.register_buffer("category_codes", F.normalize(codes))
        if variant == "kernel":
            return
        self.log_scale = nn.Parameter(torch.zeros(()))
        if variant == "temperature":
            return
        rng = torch.Generator().manual_seed(seed)
        width = 32
        self.project = Linear(8, width, rng)
        self.blocks = nn.ModuleList(
            AttentionBlock(width, 4, rng) for _ in range(4 if variant == "transformer" else 0)
        )
        self.output = Linear(width, 1, rng)
        # All variants start exactly at the v2 kernel.
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.zero_()

    def feature_weights(self, context, labels, regression):
        c, f, _ = context.shape
        if self.variant == "kernel":
            return context.new_ones(f)
        if self.variant == "temperature":
            return self.log_scale.clamp(-3, 3).exp().expand(f)
        # Squared class covariances ignore arbitrary label numbering. Centered
        # squares capture dependence that has no linear correlation.
        centered = context - context.mean(0)
        response = labels - labels.mean(0)
        response = response / response.square().sum(1).mean().clamp_min(1e-6).sqrt()

        def association(x):
            z = x - x.mean(0)
            norm = z.square().sum(-1).mean(0).clamp_min(1e-6)
            cross = (z.flatten(1).T @ response / c).reshape(f, -1)
            return (cross.square().sum(-1) / norm).clamp_min(0).sqrt()

        effects = torch.stack(
            [association(centered), association(centered.square()), association(centered.sign())],
            dim=-1,
        )
        stats = torch.cat(
            (
                effects,
                torch.log1p(c * effects.square()),
                context.new_full((f, 1), math.log(f)),
                context.new_full((f, 1), float(regression)),
            ),
            dim=1,
        )
        tokens = F.gelu(self.project(stats))
        for block in self.blocks:
            tokens = block(tokens, tokens, {}, "")
        logits = self.output(F.layer_norm(tokens, (tokens.shape[-1],))).squeeze(-1)
        return (self.log_scale + logits).clamp(-3, 3).exp()

    def forward(self, view):
        if type(view) not in (PredictorView, CompactPredictorView):
            raise TypeError("expected predictor view without query targets")
        p = model.pack_input(view, self.config, self.category_codes.device)
        c = view.context_count
        regression = view.task_type == "regression"
        labels = (
            p.targets.float() if regression else F.one_hot(p.targets, len(view.classes)).float()
        )
        cells = torch.cat(
            (p.numeric.clamp(-5, 5).unsqueeze(-1), self.category_codes[p.category]), -1
        )
        weights = self.feature_weights(cells[:c], labels, regression)
        features = (cells * weights.sqrt()[None, :, None]).flatten(1)
        keys = features[:c]
        penalty = 0.5 * keys.square().sum(1)
        scale = 2 / math.sqrt(len(view.features))
        parts = []
        for query in features[c:].split(max(1, 4194304 // c)):
            attention = ((query @ keys.T - penalty) * scale).softmax(-1)
            parts.append(attention @ labels)
        base = torch.cat(parts)
        if regression:
            values = base.double() * p.scale + p.location
            return model.Prediction(
                view.query_ids, (), values, base, target_location=p.location, target_scale=p.scale
            )
        logits = (base + 1 / (c * self.config.max_classes)).log()
        return model.Prediction(view.query_ids, view.classes, logits.softmax(-1), logits)
