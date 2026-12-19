"""Feature-only coverage of the local development contexts. No mixture selection."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import walkthrough_reference as reference
from compare_reference import IDENTITY, official
from context_study import read
from encoding_study import save
from measure import descriptors
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from walkthrough_study import collect

from r0.modules import comparison

SEEDS = range(366, 466)
SIZE = 614


def describe(rows, categories):
    if not rows or any(len(row) != len(categories) for row in rows):
        raise ValueError("unexpected context schema")
    x = np.empty((len(rows), len(categories)), dtype=np.float64)
    for j, is_category in enumerate(categories):
        col = [row[j] for row in rows]
        if is_category:
            levels = sorted(set(col) - {None})
            codes = {label: i for i, label in enumerate(levels)}
            col = [codes.get(v, np.nan) for v in col]
        x[:, j] = col
    if np.isinf(x).any():
        raise ValueError("infinite feature")
    empty = np.isnan(x).all(axis=0)
    missing = float(np.isnan(x).mean())
    # An unobserved feature has no variance. Preserve its width and missing fraction.
    x[:, empty] = 0.0
    result = descriptors(x, len(rows))
    result["missing"] = missing
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite context statistics")
    return result, int(empty.sum())


def contexts(root, tables, evidence):
    if evidence["frozen_primary"] is not None:
        raise ValueError("development inputs only")
    _, records, _ = official(root / "official" / "single", evidence)
    result = {}
    for spec, record in zip(comparison.arena_panel(PANEL), records, strict=True):
        episode = comparison.arena_table(tables, spec).episode
        view = episode.predictor_view()
        expected = dict(
            did=spec.did,
            task=view.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
            classes=list(view.classes),
            query_ids=list(view.query_ids),
        )
        if any(record[k] != expected[k] for k in IDENTITY):
            raise ValueError("different development input")
        rows = [r.values for r in view.context]
        categories = [f.kind == "categorical" for f in view.features]
        n = min(len(rows), SIZE)
        features = []
        empty = 0
        for seed in SEEDS:
            ids = np.random.default_rng([seed, spec.did]).choice(len(rows), n, replace=False)
            entry, count = describe([rows[k] for k in ids], categories)
            empty += count
            features.append(entry)
        result[str(spec.did)] = dict(
            task=view.task_type, size=n, features=features, empty_columns=empty
        )
        print(f"contexts={len(result)}/48 n={n} empty_columns={empty}", flush=True)
    tasks = Counter(r["task"] for r in result.values())
    if tasks != {"binary": 29, "multiclass": 7, "regression": 12}:
        raise ValueError("wrong development sample")
    return dict(
        diagnostic_only=True,
        panel_sha256=evidence["panel_sha256"],
        seed_range=[min(SEEDS), max(SEEDS)],
        contexts=result,
    )


def hits(panel, examples):
    from extra_real import SEEDS as expected
    from extra_real import compare

    if expected != SEEDS:
        raise ValueError("incompatible reference sampling")
    reports = {}
    for task in ("classification", "regression"):
        group = {
            k: v["features"]
            for k, v in examples.items()
            if (v["task"] == "regression") == (task == "regression")
        }
        reports[task] = compare(panel, task, group)
    return reports


def summarize(results, examples, names):
    if len(results) != 32:
        raise ValueError("incomplete synthetic reference")
    summary = {}
    for group in ("binary", "multiclass", "regression", "all", "short", "full"):
        ids = [
            k
            for k, v in examples.items()
            if group in ("all", v["task"], "short" if v["size"] < SIZE else "full")
        ]
        scores = Counter()
        for result in results:
            merged = {k: v for task in result.values() for k, v in task["by_table"].items()}
            if set(merged) != set(examples):
                raise ValueError("different measured inputs")
            for key in ids:
                scores.update(merged[key]["hits"])
        n = len(results) * len(SEEDS) * len(ids)
        if not n or set(names) != scores.keys() or not all(0 <= v <= n for v in scores.values()):
            raise ValueError("incomplete development comparison")
        summary[group] = dict(
            datasets=len(ids),
            fractions={label: scores[alias] / n for alias, label in names.items()},
        )
    return summary


def study(examples, pairs, candidates, log):
    names = {name: name for name in candidates}
    # The historical comparator calls the first fixed candidate "best" regardless
    # of performance. Map it back to its actual name before publishing results.
    first = next(iter(candidates))
    names = dict(anchor="anchor", baseline="native", best=names.pop(first), **names)
    results = []
    with log.open("x") as f:
        for record, anchor, baseline in pairs:
            panel = {"anchor": anchor, "baseline": baseline}
            panel.update({k: candidates[v] for k, v in names.items() if k not in panel})
            result = hits(panel, examples)
            results.append(result)
            entry = dict(seed=record["seed"], aliases=names, results=result)
            print(json.dumps(entry, allow_nan=False), file=f, flush=True)
            print(f"panels={len(results)}/32", flush=True)
    return summarize(results, examples, names)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = contexts(args.root, args.tables, read(args.control))
    pairs, exclude = reference.load_pairs(args.bank)
    draws, pins = collect(args.root, args.pool, exclude)
    log = args.out.with_suffix(".jsonl")
    fractions = study(data["contexts"], pairs, draws, log)
    save(
        args.out,
        dict(
            diagnostic_only=True,
            panel_sha256=data["panel_sha256"],
            historical_panels=reference.BANK,
            seed_range=data["seed_range"],
            source_audits=pins,
            details=reference.sha(log.read_bytes()),
            empty_columns=sum(t["empty_columns"] for t in data["contexts"].values()),
            results=fractions,
        ),
    )
