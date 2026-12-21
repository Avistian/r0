"""Independently score private 15k predictions. Use no model or scoring library for the math."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent / "extended"


def ranking(scores, positive):
    """Count wins and weight precision by recall gain at each distinct score."""
    total = sum(positive)
    negatives = len(positive) - total
    if not total or not negatives:
        raise ValueError("need both labels")
    levels = Counter()
    hits = Counter()
    for score, yes in zip(scores, positive, strict=True):
        if not 0 <= score <= 1:
            raise ValueError("invalid probability")
        levels[score] += 1
        hits[score] += int(yes)
    ahead = positives = wins = 0
    area = 0.0
    for level in sorted(levels, reverse=True):
        size = levels[level]
        good = hits[level]
        tied = size - good
        beaten = negatives - (ahead - positives) - tied
        wins += good * (2 * beaten + tied)
        ahead += size
        positives += good
        area += good * positives / ahead
    return wins / (2 * total * negatives), area / total


def score(context, truth, classes, values):
    """Compute Brier score or RMSE and the two fixed minority decisions with scalar arithmetic."""
    if len(truth) != len(values) or not values:
        raise ValueError("wrong prediction count")
    if not classes:
        center = fmean(context)
        mse = fmean((y - value) ** 2 for y, value in zip(truth, values, strict=True))
        return math.sqrt(mse), math.sqrt(fmean((y - center) ** 2 for y in truth)), None
    if set(context) != set(classes) or not set(truth) <= set(classes):
        raise ValueError("unknown class")
    fractions = [context.count(label) / len(context) for label in classes]
    errors, constants = [], []
    for y, probabilities in zip(truth, values, strict=True):
        if not math.isclose(math.fsum(probabilities), 1, abs_tol=1e-6) or any(
            not 0 <= p <= 1 for p in probabilities
        ):
            raise ValueError("invalid probability vector")
        target = [int(y == label) for label in classes]
        errors.append(math.fsum((v - z) ** 2 for v, z in zip(probabilities, target, strict=True)))
        constants.append(math.fsum((f - z) ** 2 for f, z in zip(fractions, target, strict=True)))
    rare = None
    if len(classes) == 2 and min(fractions) < 0.2:
        i = fractions.index(min(fractions))
        yes = [y == classes[i] for y in truth]
        scores = [p[i] for p in values]
        auc, ap = ranking(scores, yes)
        calls = [p.index(max(p)) == i for p in values]
        lower = [s > fractions[i] for s in scores]

        def rate(decisions, target):
            return fmean(v for v, label in zip(decisions, yes, strict=True) if label == target)

        rare = dict(
            roc_auc=auc,
            average_precision=ap,
            prevalence=fmean(yes),
            predicted_rate=fmean(calls),
            recall=rate(calls, True),
            majority_recall=1 - rate(calls, False),
            context_recall=rate(lower, True),
            context_fpr=rate(lower, False),
        )
    return fmean(errors), fmean(constants), rare


def read(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def check(tables, evaluation):
    # Use the same input parser and authenticated development membership only.
    from graph_supply import dev_panel

    from r0.modules import comparison

    dev_panel.sources(tables)
    episodes = [
        comparison.arena_table(tables, spec).episode for _, spec in dev_panel.descriptors("A")
    ]
    snapshots = read("identities.csv")
    variants = set(
        product(("tabicl", "axial", "latent-row"), ("36701", "36702"), ("0", "2500", "5000"))
    )
    checked = Counter()
    maxima = {}

    def compare(metric, actual, recorded):
        difference = abs(actual - float(recorded))
        if not math.isclose(actual, float(recorded), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{metric} differs from publication")
        maxima[metric] = max(maxima.get(metric, 0), difference)

    for snapshot in snapshots:

        def key(row):
            return row["arm"], row["seed"], row["step"]

        arm, seed, step = key(snapshot)
        variants.remove((arm, seed, step))
        path = evaluation / f"medium-muon-{arm}-{seed}-{step}" / "queries.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != snapshot["queries_sha256"]:
            raise ValueError("wrong prediction file")
        records = json.loads(raw)["datasets"]
        minority = []
        rows = read(f"errors-{step}.csv")
        for episode, row, detail in zip(episodes, rows, records, strict=True):
            view = episode.predictor_view()
            if (
                list(view.query_ids) != detail["query_ids"]
                or list(view.classes) != detail["classes"]
                or episode.episode_id != detail["split_sha256"]
                or episode.source_task_id != detail["source_sha256"]
            ):
                raise ValueError("changed dataset or order")
            error, simple, rates = score(
                view.context_targets, episode.query_targets, view.classes, detail["values"]
            )
            compare("error", error, row[f"{arm}_{seed}"])
            compare("constant", simple, row["simple"])
            if int(row["imbalanced"]) != int(rates is not None):
                raise ValueError("changed minority population")
            if rates:
                minority.append(rates)
            checked["predictions"] += len(view.query_ids)
            checked["datasets"] += 1
        if len(minority) != 16:
            raise ValueError("missing minority dataset")
        (rare,) = (r for r in read("minority.csv") if key(r) == key(snapshot))
        for field in (
            "roc_auc",
            "average_precision",
            "prevalence",
            "predicted_rate",
            "recall",
            "majority_recall",
        ):
            compare(field, fmean(r[field] for r in minority), rare[field])
        if step != "0":
            (context,) = (
                r
                for r in read("thresholds.csv")
                if key(r) == key(snapshot) and r["rule"] == "context"
            )
            for field, column in (
                ("context_recall", "recall"),
                ("context_fpr", "false_positive_rate"),
            ):
                compare(field, fmean(r[field] for r in minority), context[column])
        checked["minority"] += len(minority)
    if variants:
        raise ValueError("missing paired runs")
    return dict(counts=dict(checked), maximum_absolute_difference=maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.tables, args.eval), sort_keys=True, allow_nan=False))
