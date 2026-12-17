"""Measure controls on the local development split, keeping frozen refusals separate."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from mixture367.evaluate_arena import PANEL

from r0.modules import comparison
from r0.modules.comparison.lib.predictors import Baseline, Unsupported


def group_rare(context, queries):
    """Collapse only the tail of oversized tree inputs. Preserve unseen and missing."""
    x = [list(row) for row in context["values"]]
    q = [list(row) for row in queries["values"]]
    changed = 0
    for j, f in enumerate(context["features"]):
        if f["kind"] != "categorical":
            continue
        counts = Counter(row[j] for row in x if row[j] is not None)
        if len(counts) <= 255:
            continue
        changed += 1
        keep = set(sorted(counts, key=lambda v: (-counts[v], v))[:254])
        for row in x + q:
            v = row[j]
            if v is not None:
                # A prefix on every retained value avoids collisions with the tail.
                row[j] = "value:" + v if v in keep else "tail" if v in counts else "unseen"
    if not changed:
        raise ValueError("unexpected baseline refusal")
    return dict(context, values=x), dict(queries, values=q), changed


def controls(table):
    e = table.episode
    view = e.predictor_view()
    context = dict(
        task=view.task_type,
        features=[asdict(f) for f in view.features],
        classes=list(view.classes),
        row_ids=[r.id for r in view.context],
        values=[r.values for r in view.context],
        targets=list(view.context_targets),
    )
    queries = dict(row_ids=list(view.query_ids), values=[r.values for r in view.queries])
    row = dict(
        did=table.spec.did,
        rows=table.spec.rows,
        predictors=table.spec.predictors,
        task=view.task_type,
        missing=table.missing,
        source_sha256=e.source_task_id,
        split_sha256=e.episode_id,
        categorical=any(f.kind == "categorical" for f in view.features),
        grouped_columns=0,
    )
    for name in ("simple", "boosted_tree"):
        baseline = Baseline(name)
        try:
            baseline.fit(context)
        except Unsupported as exc:
            if name != "boosted_tree" or str(exc) != "more than 255 context categories":
                raise
            grouped, queries, row["grouped_columns"] = group_rare(context, queries)
            baseline.fit(grouped)
        ids, values = baseline.predict(queries)
        scores = comparison.score(
            view.task_type,
            context["classes"],
            list(view.query_ids),
            list(e.query_targets),
            ids,
            values,
        )
        row[name] = scores["brier" if view.classes else "rmse"]
    return row


def check(tables, previous):
    digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    if previous["descriptors_sha256"] != digest or previous["primary"] is not None:
        raise ValueError("expected the archived incomplete development panel")
    original = {r["did"]: r for r in previous["datasets"]}
    refused = {
        r["did"]
        for r in previous["refusals"]
        if r["reason"] == "Unsupported: more than 255 context categories"
    }
    result = []
    for i, desc in enumerate(comparison.arena_panel(PANEL), 1):
        row = controls(comparison.arena_table(tables, desc))
        if row["grouped_columns"]:
            if desc.did not in refused:
                raise ValueError("changed high-cardinality slice")
        elif any(
            row[k] != original[desc.did][k]
            for k in ("task", "source_sha256", "split_sha256", "simple", "boosted_tree")
        ):
            raise ValueError("mismatch with archived control")
        result.append(row)
        print(f"development={i}/48 grouped={row['grouped_columns']}", flush=True)
    if len(result) != 48 or len(original) != 42 or len(refused) != 6:
        raise ValueError("unexpected panel coverage")
    return dict(
        panel_sha256=digest,
        protocol="diagnostic-tree-tail-254-v1",
        frozen_primary=None,
        rows=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = check(args.tables, json.loads(args.previous.read_bytes()))
    with args.out.open("x") as stream:
        print(json.dumps(report, allow_nan=False), file=stream)
