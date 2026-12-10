"""Paired query scores with independent exact-posterior references."""

import math
from collections.abc import Sequence
from dataclasses import asdict, replace
from statistics import NormalDist, mean, median
from typing import Any

import torch

from r0.modules.episodes import Episode
from r0.modules.model import Prediction, TinyLearner
from r0.modules.oracles import ClassificationSpec, GPSpec, classification, gp
from r0.modules.training.lib.loss import query_loss


def _reference(episode: Episode, prediction: Prediction) -> dict[str, Any]:
    if episode.task_type != "regression":
        classes = episode.classes
        spec = ClassificationSpec(
            "beta_bernoulli" if len(classes) == 2 else "dirichlet_categorical",
            classes,
            (1.0,) * len(classes),
            classes[1] if len(classes) == 2 else None,
        )
        oracle = classification(episode.predictor_view(), spec)
        probabilities = prediction.values.detach().cpu().double()
        truth = torch.tensor([classes.index(str(y)) for y in episode.query_targets])
        expected = torch.tensor(oracle.probabilities, dtype=torch.float64)
        return {
            "prior_loss": math.log(len(classes)),
            "oracle_loss": mean(
                -math.log(p[classes.index(str(y))])
                for p, y in zip(oracle.probabilities, episode.query_targets, strict=True)
            ),
            "oracle_error": float((probabilities - expected).abs().mean()),
            "brier": float(
                (probabilities - torch.nn.functional.one_hot(truth, len(classes)))
                .square()
                .sum(-1)
                .mean()
            ),
            "accuracy": float((probabilities.argmax(-1) == truth).double().mean()),
            "oracle_predictions": oracle.probabilities,
        }
    oracle = gp(episode.predictor_view(), GPSpec("rbf", noise_variance=0.1, length_scale=1.0))
    assert prediction.quantiles is not None
    levels = prediction.levels
    normals = tuple(NormalDist().inv_cdf(level) for level in levels)
    oracle_quantiles = tuple(
        tuple(mu + math.sqrt(var) * z for z in normals)
        for mu, var in zip(oracle.mean, oracle.observation_variance, strict=True)
    )
    targets = torch.tensor([float(y) for y in episode.query_targets], dtype=torch.float64)
    quantiles = prediction.quantiles.detach().cpu()
    reference = torch.tensor(oracle_quantiles, dtype=torch.float64)
    prior = torch.tensor([math.sqrt(1.1) * z for z in normals], dtype=torch.float64)[
        None
    ].expand_as(reference)

    def score(values: torch.Tensor) -> float:
        errors = targets[:, None] - values
        tau = torch.tensor(levels, dtype=torch.float64)
        return float(torch.maximum(tau * errors, (tau - 1) * errors).mean())

    return {
        "prior_loss": score(prior),
        "oracle_loss": score(reference),
        "oracle_error": float((quantiles - reference).abs().mean()),
        "median_oracle_error": float((quantiles[:, 9] - torch.tensor(oracle.mean)).abs().mean()),
        "query_mse": float((quantiles[:, 9] - targets).square().mean()),
        "raw_crossing_frequency": float(
            (prediction.raw[:, 1:] < prediction.raw[:, :-1]).float().mean()
        ),
        "oracle_predictions": oracle_quantiles,
        "oracle_observation_variance": oracle.observation_variance,
        "oracle_stabilized": oracle.stabilized,
    }


def evaluate_episodes(model: TinyLearner, episodes: Sequence[Episode]) -> list[dict[str, Any]]:
    """Return per-episode paired scores and inspectable inputs; never fit or select."""
    training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for episode in episodes:
                prediction = model(episode.predictor_view())
                permuted = replace(
                    episode,
                    context_targets=episode.context_targets[1:] + episode.context_targets[:1],
                )
                shuffled = model(permuted.predictor_view())
                rows.append(
                    {
                        "task_id": episode.episode_id,
                        "kind": episode.task_type,
                        "query_ids": list(prediction.query_ids),
                        "episode": asdict(episode),
                        "loss": float(query_loss(prediction, episode, decoded=True)),
                        "training_loss": float(query_loss(prediction, episode)),
                        "shuffled_loss": float(query_loss(shuffled, episode, decoded=True)),
                        "predictions": prediction.values.detach().cpu().tolist(),
                        "quantiles": None
                        if prediction.quantiles is None
                        else prediction.quantiles.detach().cpu().tolist(),
                        "permutation": list(range(1, len(episode.context))) + [0],
                        "assignment_changed": permuted.context_targets != episode.context_targets,
                        **_reference(episode, prediction),
                    }
                )
    finally:
        model.train(training)
    return rows


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for kind in sorted({str(row["kind"]) for row in rows}):
        selected = [row for row in rows if row["kind"] == kind]
        numeric = [key for key, value in selected[0].items() if type(value) in (float, int)]
        result[kind] = {key: mean(row[key] for row in selected) for key in numeric}
    return result


def learning_acceptance(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """The predeclared three-seed gate; missing seeds cannot become a pass."""
    if len(pairs) != 3:
        return {"status": "INCOMPLETE", "reason": "three final seed results required"}
    kinds: dict[str, Any] = {}
    for kind in ("regression", "binary", "multiclass"):
        initial = [1 - after[kind]["loss"] / before[kind]["loss"] for before, after in pairs]
        prior = [1 - after[kind]["loss"] / after[kind]["prior_loss"] for _, after in pairs]
        passed = (
            all(value > 0 for value in initial)
            and median(initial) >= 0.05
            and median(prior) >= 0.05
        )
        kinds[kind] = {
            "status": "PASS" if passed else "FAIL",
            "initial_improvements": initial,
            "prior_improvements": prior,
        }
    shuffled = [
        1 - after["regression"]["loss"] / after["regression"]["shuffled_loss"] for _, after in pairs
    ]
    passed = all(row["status"] == "PASS" for row in kinds.values()) and all(
        v >= 0.1 for v in shuffled
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "kinds": kinds,
        "shuffle_improvements": shuffled,
    }


def learning_curve_point(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Fixed-checkpoint diagnostics; grouping never fits or selects a predictor."""
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        if row["kind"] != "binary":
            continue
        episode = row["episode"]
        positive = episode["classes"][1]
        context = episode["context_targets"]
        key = (len(context), sum(str(value) == positive for value in context))
        groups.setdefault(key, []).append(row)
    counts: list[dict[str, Any]] = []
    for (context_rows, ones), samples in sorted(groups.items()):
        counts.append(
            {
                "context_rows": context_rows,
                "ones": ones,
                "episodes": len(samples),
                "predicted_probability": mean(
                    probability[1] for row in samples for probability in row["predictions"]
                ),
                "oracle_probability": mean(
                    probability[1] for row in samples for probability in row["oracle_predictions"]
                ),
                "observed_query_fraction": mean(
                    str(value) == row["episode"]["classes"][1]
                    for row in samples
                    for value in row["episode"]["query_targets"]
                ),
            }
        )
    return {"metrics": summarize(rows), "binary_context_counts": counts}
