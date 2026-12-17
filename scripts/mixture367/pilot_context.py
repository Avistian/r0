"""Versioned #367 training adapter and synthetic collapse checks."""

from dataclasses import replace

import torch

from r0.modules.episodes import CompactPredictorView, Feature, PredictorView, Row


def active_vocabulary(episode):
    """The upstream adapter declared capacity ten even for two-label draws."""
    if episode.task_type == "regression":
        return episode
    view = episode.predictor_view()
    seen = set(view.context_targets)
    classes = tuple(label for label in view.classes if label in seen)
    if len(classes) < 2:
        raise ValueError("pilot classification requires two observed classes")
    if classes == view.classes:
        return episode
    metadata = dict(
        classes=classes,
        task_type="binary" if len(classes) == 2 else "multiclass",
        class_provenance="pilot context labels v2",
    )
    # Episode validation rejects unseen query labels. Never extend the vocabulary
    # based on query targets, or change the underlying prepared pool.
    if isinstance(view, CompactPredictorView):
        compact = CompactPredictorView(
            features=view.features,
            values=view.values,
            tags=view.tags,
            strings=view.strings,
            row_ids=view.row_ids,
            context_count=view.context_count,
            context_targets=view.context_targets,
            **metadata,
        )
        return replace(episode, view=compact)
    return replace(episode, **metadata)


class ActiveVocabularySource:
    """Preserve physical schedule identity, acknowledgements and recovery."""

    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        return getattr(self.source, name)

    def next_batch(self):
        return tuple(active_vocabulary(e) for e in self.source.next_batch())


@torch.inference_mode()
def context_check(learner):
    """Both signs have identical priors. A constant predictor cannot pass."""
    training = learner.training
    learner.eval()
    result = {}
    try:
        for regression in (False, True):
            task = "regression" if regression else "binary"
            view = PredictorView(
                task,
                (Feature("x", "continuous"),),
                tuple(Row(str(i), (float(i),)) for i in range(-16, 17) if i),
                (-1.0,) * 16 + (1.0,) * 16 if regression else ("a",) * 16 + ("b",) * 16,
                (Row("left", (-10.5,)), Row("right", (10.5,))),
                () if regression else ("a", "b"),
                None if regression else "synthetic",
            )
            reversed_view = replace(view, context_targets=view.context_targets[::-1])
            target = torch.tensor([-1.0, 1.0] if regression else [0.0, 1.0])
            ratios = []
            for prediction in learner.forward_batch([view, reversed_view]):
                values = prediction.values[:, -1].float().cpu()
                ratios.append(float((values - target).square().mean() / target.var(unbiased=False)))
                target = target.flip(0)
            result[task] = max(ratios)
    finally:
        learner.train(training)
    return result


def controls():
    """Tiny synthetic E0 probe with an independent posterior and shortcut controls."""
    from r0.modules import model
    from r0.modules.episodes import Episode
    from r0.modules.oracles import ClassificationSpec, classification

    episode = Episode(
        "pilot-coin",
        "pilot-coin",
        "binary",
        (Feature("x", "continuous"),),
        tuple(Row(f"c{i}", (float(i),)) for i in range(6)),
        ("H",) * 5 + ("T",),
        (Row("a", (-1.0,)), Row("b", (10.0,))),
        ("H", "T"),
        ("H", "T"),
        "declared",
    )
    oracle = classification(
        episode.predictor_view(), ClassificationSpec("beta_bernoulli", ("H", "T"), (1.0, 1.0), "H")
    )
    learner = model.TinyLearner(
        model.LearnerConfig(), rng=torch.Generator().manual_seed(36701)
    ).eval()

    def predict(e):
        with torch.no_grad():
            return learner(e.predictor_view()).values

    original = predict(episode)
    mutated = predict(replace(episode, query_targets=("T", "H")))
    permuted = predict(replace(episode, queries=episode.queries[::-1], query_targets=("T", "H")))
    altered = predict(replace(episode, context_targets=("T",) * 5 + ("H",)))
    probabilities = oracle.probabilities
    brier = (
        sum(
            sum((p - float(i == j)) ** 2 for i, p in enumerate(row))
            for j, row in enumerate(probabilities)
        )
        / 2
    )
    return dict(
        posterior=probabilities[0],
        exact_brier=brier,
        query_mutation_delta=float((original - mutated).abs().max()),
        query_order_delta=float((original - permuted.flip(0)).abs().max()),
        context_mutation_delta=float((original - altered).abs().max()),
    )
