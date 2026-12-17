"""Task-balanced skill and paired companions on the #367 selection panel."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, median
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from r0.modules.model import TinyLearner

from .arena import DESCRIPTORS, ArenaTable, arena_panel, arena_table
from .contracts import Array
from .predictors import Baseline
from .scoring import score
from .storage import Document

TASKS = ("binary", "multiclass", "regression")


def _mean(values: Iterable[float]) -> float | None:
    numbers = list(values)
    return fmean(numbers) if numbers else None


def _metrics(rows: list[Document]) -> Document:
    metrics = dict(
        count=len(rows),
        median_skill=median(r["skill"] for r in rows) if rows else None,
        win_rate_vs_simple=_mean(r["r0"] < r["simple"] for r in rows),
        min_baseline_gap=min((r["simple"] - r["boosted_tree"] for r in rows), default=None),
        mean_skill=_mean(r["skill"] for r in rows),
        mean_brier=_mean(r["r0"] for r in rows if r["task"] != "regression"),
        mean_log_loss=_mean(r["log_loss"] for r in rows if r.get("log_loss") is not None),
        mean_rmse=_mean(r["r0"] for r in rows if r["task"] == "regression"),
        win_rate=_mean(r["r0"] < r["boosted_tree"] for r in rows),
        mean_rank=_mean(r["rank"] for r in rows),
    )

    if any("ece" in r for r in rows):
        for key in ("mae", "accuracy", "ece"):
            metrics["mean_" + key] = _mean(r[key] for r in rows if r.get(key) is not None)
    return metrics


def top_label_ece(classes: list[str], targets: list[object], predictions: Array) -> float:
    """V19. Split sorted top-label probabilities into 15 equal-mass bins."""
    confidence = predictions.max(axis=1)
    actual = np.asarray([classes.index(str(t)) for t in targets])
    correct = predictions.argmax(axis=1) == actual
    order = np.argsort(confidence, kind="stable")
    bins = np.array_split(order, min(15, len(order)))
    return math.fsum(abs(float(confidence[b].sum()) - int(correct[b].sum())) for b in bins) / len(
        order
    )


def arena_summary(records: list[Document]) -> Document:
    """One vote per valid table within each task, then one vote per task."""
    if len({r["did"] for r in records}) != len(records):
        raise ValueError("duplicate dataset")
    datasets: list[Document] = []
    for r in records:
        baselines = (r["simple"], r["boosted_tree"])
        if r["task"] not in TASKS or any(
            not math.isfinite(x) or x < 0 for x in (*baselines, r["r0"])
        ):
            raise ValueError("invalid task or loss")
        denominator = r["simple"] - r["boosted_tree"]
        if denominator <= 0:
            datasets.append(dict(r, status="NONPOSITIVE_DENOMINATOR", skill=None, rank=None))
            continue
        skill = (r["simple"] - r["r0"]) / denominator
        if not math.isfinite(skill):
            raise ValueError("nonfinite normalized skill")
        rank = 1 + sum((x < r["r0"]) + 0.5 * (x == r["r0"]) for x in baselines)
        datasets.append(dict(r, status="SCORED", skill=skill, rank=rank))

    valid = [r for r in datasets if r["skill"] is not None]
    slices = {task: _metrics([r for r in valid if r["task"] == task]) for task in TASKS}
    primary = (
        fmean(slices[task]["mean_skill"] for task in TASKS)
        if all(slices[task]["count"] for task in TASKS)
        else None
    )
    slices.update(
        width_le_64=_metrics([r for r in valid if r["predictors"] <= 64]),
        width_gt_64=_metrics([r for r in valid if r["predictors"] > 64]),
        missing=_metrics([r for r in valid if r["missing"]]),
        complete=_metrics([r for r in valid if not r["missing"]]),
        rows_ge_10000=_metrics([r for r in valid if r["rows"] >= 10_000]),
    )
    return dict(primary=primary, overall=_metrics(valid), slices=slices, datasets=datasets)


def evaluate_arena_table(
    table: ArenaTable, learner: TinyLearner, *, query_records: list[Document] | None = None
) -> Document:
    """Evaluate every predictor on the same query IDs with context-only fits."""
    import torch

    if learner.training:
        raise ValueError("evaluation requires eval mode")
    episode = table.episode
    view = episode.predictor_view()
    classes, ids = list(view.classes), list(view.query_ids)
    metric = "brier" if classes else "rmse"

    def measures(prediction_ids: list[str], values: Array) -> Document:
        return score(
            view.task_type, classes, ids, list(episode.query_targets), prediction_ids, values
        )

    context = dict(
        task=view.task_type,
        features=[asdict(f) for f in view.features],
        classes=classes,
        row_ids=[r.id for r in view.context],
        values=[r.values for r in view.context],
        targets=list(view.context_targets),
    )
    queries = dict(row_ids=ids, values=[r.values for r in view.queries])
    losses: dict[str, float] = {}
    baseline_values: Document = {}
    for name in ("simple", "boosted_tree"):
        baseline = Baseline(name)
        baseline.fit(context)
        baseline_ids, probabilities = baseline.predict(queries)
        if baseline_ids != ids:
            raise ValueError("baseline changed query order")
        losses[name] = measures(ids, probabilities)[metric]
        if query_records is not None:
            baseline_values[name] = probabilities.tolist()

    with torch.inference_mode():
        pred = learner.forward(view)
    if pred.classes != view.classes or pred.query_ids != view.query_ids:
        raise ValueError("learner changed query or class order")
    values = pred.values.double().cpu()
    predictions: Array = (values if classes else values.squeeze(-1)).numpy()
    learner_scores = measures(ids, predictions)
    losses["r0"] = learner_scores[metric]
    log_loss = None
    if classes:
        logits = pred.raw[:, : len(classes)].double().cpu()
        truth = torch.tensor([classes.index(str(t)) for t in episode.query_targets])
        log_loss = torch.nn.functional.cross_entropy(logits, truth).item()
    if query_records is not None:
        query_records.append(
            dict(
                did=table.spec.did,
                task=view.task_type,
                source_sha256=episode.source_task_id,
                split_sha256=episode.episode_id,
                classes=classes,
                query_ids=ids,
                targets=list(episode.query_targets),
                r0=predictions.tolist(),
                **baseline_values,
            )
        )
    return dict(
        **asdict(table.spec),
        task=view.task_type,
        missing=table.missing,
        source_sha256=episode.source_task_id,
        split_sha256=episode.episode_id,
        context=view.context_count,
        queries=len(ids),
        metric=metric,
        log_loss=log_loss,
        mae=learner_scores.get("mae"),
        accuracy=learner_scores.get("accuracy"),
        ece=top_label_ece(classes, list(episode.query_targets), predictions) if classes else None,
        **losses,
    )


def evaluate_arena(
    root: Path,
    descriptors: Path,
    learner: TinyLearner,
    *,
    target: str = "target",
    progress: Callable[[int, Document], None] | None = None,
    query_records: list[Document] | None = None,
) -> Document:
    """Visit every pinned ID. Refuse selection when the panel cannot be completed."""
    records: list[Document] = []
    refusals: list[Document] = []
    for position, spec in enumerate(arena_panel(descriptors), 1):
        try:
            table = arena_table(root, spec, target=target)
            records.append(evaluate_arena_table(table, learner, query_records=query_records))
        except FileNotFoundError:
            refusals.append(dict(did=spec.did, reason="missing local table"))
        except (ValueError, OSError) as exc:
            refusals.append(dict(did=spec.did, reason=f"{type(exc).__name__}: {exc}"))
        if progress is not None:
            if records and records[-1]["did"] == spec.did:
                progress(position, arena_summary([records[-1]])["datasets"][0])
            else:
                progress(position, dict(did=spec.did, task=spec.task, status="REFUSED"))
    result = arena_summary(records)
    if refusals:
        result["primary"] = None
    return dict(
        **result,
        version="tabarena-v0.1-dev-367-v1",
        descriptors_sha256=DESCRIPTORS,
        seed=367,
        target=target,
        refusals=refusals,
        status="INCOMPLETE" if result["primary"] is None else "SCORED",
    )
