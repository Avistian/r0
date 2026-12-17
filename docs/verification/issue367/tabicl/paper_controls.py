"""Context-only linear and nearest-neighbor comparisons on #367 development queries."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
from compare_reference import digest
from context_study import read
from mixture367.evaluate_arena import PANEL
from sklearn.metrics.pairwise import euclidean_distances

from r0.modules import comparison
from r0.modules.comparison.lib.predictors import Baseline


def predict(context, queries):
    """Reuse the frozen linear fit and its transformation for both controls."""
    if len(context["row_ids"]) < 5 or set(context["row_ids"]).intersection(queries["row_ids"]):
        raise ValueError("need five or more context rows separate from queries")
    fit = []
    baseline = Baseline("linear", lambda name, ids: fit.append((name, ids)))
    baseline.fit(context)
    ids, values = baseline.predict(queries)
    if ids != queries["row_ids"] or fit != [
        (component, tuple(context["row_ids"])) for component in ("preprocessing", "estimator")
    ]:
        raise ValueError("the baseline used different rows")
    x = baseline.transform(context["values"])
    q = baseline.transform(queries["values"])
    targets = context["targets"]
    classes = context["classes"]
    y = np.asarray(targets)
    if classes:
        y = np.eye(len(classes))[[classes.index(t) for t in targets]]
    distances = euclidean_distances(q, x, squared=True)
    order = np.argsort(distances, axis=1, kind="stable")[:, :5]
    return {"linear": values, "knn": y[order].mean(axis=1)}


def measure(tables, reference):
    if reference["panel_sha256"] != digest(PANEL) or reference["frozen_primary"] is not None:
        raise ValueError("the #367 development panel changed")
    result = []
    for spec, control in zip(comparison.arena_panel(PANEL), reference["rows"], strict=True):
        episode = comparison.arena_table(tables, spec).episode
        view = episode.predictor_view()
        row = dict(
            did=spec.did,
            task=view.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
        )
        if any(control[k] != row[k] for k in row):
            raise ValueError("control does not match the dataset")
        context = dict(
            task=view.task_type,
            classes=list(view.classes),
            features=[asdict(f) for f in view.features],
            row_ids=[r.id for r in view.context],
            values=[r.values for r in view.context],
            targets=list(view.context_targets),
        )
        q = dict(row_ids=list(view.query_ids), values=[r.values for r in view.queries])
        outputs = predict(context, q)
        row["queries"] = len(q["row_ids"])
        for name, predictions in outputs.items():
            score = comparison.score(
                view.task_type,
                context["classes"],
                list(view.query_ids),
                list(episode.query_targets),
                q["row_ids"],
                predictions,
            )
            row[name] = score["brier" if view.classes else "rmse"]
        result.append(row)
        print(f"development={len(result)}/48", flush=True)
    if len(result) != 48 or sum(r["queries"] for r in result) != 40837:
        raise ValueError("missing development queries")
    return dict(
        diagnostic_only=True,
        split="development",
        panel_sha256=digest(PANEL),
        protocol="linear-v1-uniform-5nn-v1",
        sklearn=sklearn.__version__,
        rows=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = measure(args.tables, read(args.reference))
    with args.out.open("x") as stream:
        print(json.dumps(output, allow_nan=False, separators=(",", ":")), file=stream)
