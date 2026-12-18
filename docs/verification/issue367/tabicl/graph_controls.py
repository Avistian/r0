"""Evaluate the frozen simple predictors on the separate graph development population."""

import argparse
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import numpy as np
import sklearn
import torch
from encoding_study import save
from graph_contrast import estimate, matched
from graph_overlap import inspect, subset
from mixture367 import tabicl_train
from mixture367.mixture_validation import constant_error, relative_skill
from official_reference import no_network
from paper_controls import predict

from r0.modules import comparison
from r0.modules.comparison.lib.predictors import Baseline
from r0.modules.model.lib.preprocessing import pack_targets


def members(view):
    """Decode typed, fully observed generator outputs without using query labels."""
    c = view.context_count
    values = view.values.tolist()
    for j, feature in enumerate(view.features):
        category = feature.kind == "categorical"
        if not (view.tags[:, j] == (3 if category else 1)).all():
            raise ValueError("unexpected synthetic feature encoding")
        if category:
            for row in values:
                row[j] = view.strings[int(row[j])]
    context = dict(
        task=view.task_type,
        features=[asdict(f) for f in view.features],
        classes=list(view.classes),
        targets=list(view.context_targets),
        row_ids=list(view.row_ids[:c]),
        values=values[:c],
    )
    return context, dict(row_ids=list(view.query_ids), values=values[c:])


def score(view, targets, constant):
    context, queries = members(view)
    _, center, scale = pack_targets(view, torch.device("cpu"))
    if view.classes:
        expected = constant_error(view, targets, None)
    else:
        expected = math.sqrt(fmean(((float(y) - center) / scale) ** 2 for y in targets))
    if not math.isclose(constant, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("different context constant")
    fitted = []
    learner = Baseline("boosted_tree", lambda name, ids: fitted.append((name, ids)))
    learner.fit(context)
    ids, values = learner.predict(queries)
    if ids != queries["row_ids"] or fitted != [
        (component, tuple(context["row_ids"])) for component in ("preprocessing", "estimator")
    ]:
        raise ValueError("different baseline rows")
    methods = predict(context, queries)
    methods["tree"] = values
    scores = {}
    for key, predictions in methods.items():
        result = comparison.score(
            view.task_type,
            list(view.classes),
            list(view.query_ids),
            list(targets),
            ids,
            predictions,
        )
        loss = result["brier"] if view.classes else result["rmse"] / scale
        scores[key] = relative_skill(loss, constant)
    return scores


def analyze(root):
    tasks, receipt, files, anchor, models = matched(root, ["released"])
    rows = inspect(root, tasks, anchor)
    results = []
    for i, ((row, _), source) in enumerate(zip(tasks, anchor, strict=True), 1):
        inputs, truth = tabicl_train.sample(
            root / "graph-held", dict(row, window=source["window"]), 768, 256
        )
        results.append(score(inputs, truth, source["constant"]))
        if i % 8 == 0:
            print(f"baseline={i}/{len(tasks)}", flush=True)
    predictors = {
        label: np.asarray([[s[label] for s in results]]) for label in ("linear", "knn", "tree")
    }
    predictors["released"] = models["released"]["typed"]

    def group(values):
        rare = [i for i, r in enumerate(rows) if r["categorical"] and r["imbalanced"]]
        novel = [i for i in rare if not rows[i]["matches"]]
        if not novel:
            raise ValueError("missing minority controls")
        return dict(
            overall=estimate(anchor, values),
            categorical=estimate(anchor, values, categorical=True),
            no_matches=subset(rows, values, category=False),
            categorical_no_matches=subset(rows, values, category=True),
            minority_categorical=float(values[0, rare].mean()),
            minority_no_matches=float(values[0, novel].mean()),
        )

    return dict(
        diagnostic_only=True,
        split="synthetic development",
        sklearn=sklearn.__version__,
        receipt_sha256=receipt,
        reports=files,
        summary={k: group(v) for k, v in predictors.items()},
        released_minus_tree=group(predictors["released"] - predictors["tree"]),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    save(args.out, analyze(args.root))
