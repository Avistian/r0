"""Audit exact feature-vector repetition on the original training and development inputs."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from check_graph_values import first_row
from compare_reference import IDENTITY, official
from context_study import read
from encoding_study import save
from graph_profile import earlier
from mixture367 import mixture_schedule, tabicl_train, training_windows
from mixture367.evaluate_arena import PANEL
from official_reference import no_network

from r0.modules import comparison

DOC = Path(__file__).parent


def first_match(view):
    """Compare observed inputs only, including the missingness pattern."""
    if hasattr(view, "values"):
        tags, data = view.tags, view.values
        if np.any(tags == 2) or len(set(view.strings)) != len(view.strings):
            raise ValueError("expected compact float inputs and a unique category dictionary")
        visible = np.where(tags == 0, 0, data)
        return first_row(np.hstack((visible, tags)))
    seen = {}
    return np.asarray(
        [seen.setdefault(row.values, i) for i, row in enumerate((*view.context, *view.queries))]
    )


def measure(view, targets):
    """Count queries which can be answered by a unanimous exact context lookup."""
    indices = first_match(view)
    c = len(view.context_targets)
    if c == 0 or len(indices) != c + len(targets) or not len(targets):
        raise ValueError("wrong number of features or count of targets")
    n = int(np.sum(indices[:c] == np.arange(c)))
    seen = indices[c:] < c
    conflicts = correct = 0
    if seen.any():
        y = np.asarray(view.context_targets)
        ambiguous = np.zeros(c, dtype=bool)
        ambiguous[indices[:c][y[indices[:c]] != y]] = True
        keys = indices[c:][seen]
        conflicts = int(ambiguous[keys].sum())
        correct = int(np.sum((y[keys] == np.asarray(targets)[seen]) & ~ambiguous[keys]))
    return dict(
        tables=1,
        inputs=c,
        distinct=n,
        queries=len(targets),
        matches=int(seen.sum()),
        unanimous_correct=correct,
        conflicted=conflicts,
        below_half_distinct=int(2 * n < c),
        over_half_matched=int(2 * seen.sum() > len(targets)),
        any_matches=int(seen.any()),
    )


def aggregate(examples):
    total = Counter()
    share = 1.0
    for report in examples:
        total.update(report)
        share = min(share, report["distinct"] / report["inputs"])
    if not total["tables"] or total["unanimous_correct"] + total["conflicted"] > total["matches"]:
        raise ValueError("missing or inconsistent match counts")
    return dict(total, minimum_distinct_share=share)


def development(root, tables, reference):
    panel = comparison.arena_panel(PANEL)
    if reference["frozen_primary"] is not None:
        raise ValueError("development inputs only")
    _, records, _ = official(root / "official" / "single", reference)
    data = []
    for spec, record in zip(panel, records, strict=True):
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
            raise ValueError("mismatched development episode")
        data.append(measure(view, episode.query_targets))
    result = aggregate(data)
    if result["tables"] != 48 or result["queries"] != 40837:
        raise ValueError("incomplete development panel")
    return dict(split="development", panel_sha256=reference["panel_sha256"], **result)


def synthetic(pool, records):
    sources = []
    windows = []
    low = []
    for i, row in enumerate(records, 1):
        full, labels = tabicl_train.sample(pool, row, 3072, 1024)
        counts = measure(full, labels)
        sources.append(counts)
        parts = [measure(view, y) for view, y in training_windows.views(full, labels, range(4))]
        windows.extend(parts)
        if counts["below_half_distinct"] or any(s["below_half_distinct"] for s in parts):
            low.extend(parts)
        if i % 500 == 0 or i == len(records):
            print(f"tables={i}/{len(records)}", flush=True)
    return dict(
        split="synthetic training",
        original_support=aggregate(sources),
        windows=aggregate(windows),
        low_diversity_tables=len(low) // 4,
        windows_on_low_diversity_tables=aggregate(low) if low else None,
    )


def pilots(root):
    results = {}
    for key in ("fresh", "extended-1"):
        records, digest = earlier(root / f"graph-{key}")
        counts = read(root / f"graph-values-{key}.json")
        report = synthetic(root / f"graph-{key}", [r for r, _ in records])
        expected = counts["counts"]
        actual = report["windows"]
        if (
            counts["source_sha256"] != digest
            or actual["queries"] != expected["queries"]
            or actual["matches"] != expected["raw_matching_queries"]
            or actual["conflicted"] != expected["raw_conflicting_support"]
            or actual["unanimous_correct"] != expected["raw_unanimous_correct"]
        ):
            raise ValueError("different pilot query counts")
        results[key] = dict(selection_sha256=digest, **report)
    return results


def control_sources(root, letter):
    label = f"paper-v2-10000-{letter}"
    run = root.parent / label
    if (run / "interrupted").is_dir():
        run = run / "interrupted"
    plan = read(run / "schedule.json")
    spec = read(run / "audit.json")["spec"]
    prior = read(DOC / f"{label}-windows.json")
    key = mixture_schedule.digest(plan)
    if key != prior["schedule_sha256"] or spec["seed"] != prior["seed"]:
        raise ValueError("different original draw")
    sources = training_windows.sources(plan["training"], spec)
    if len(sources) != 10000:
        raise ValueError("incomplete training draw")
    return key, prior["seed"], sources


def control(root, pool, letter):
    key, seed, sources = control_sources(root, letter)
    result = synthetic(pool, sources)
    if result["windows"]["queries"] != 10240000 or result["original_support"]["tables"] != 10000:
        raise ValueError("incomplete training draw")
    return dict(schedule_sha256=key, seed=seed, **result)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--letter", choices=["a", "b"])
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.letter and args.pool and not (args.tables or args.reference):
        study = control(args.root, args.pool, args.letter)
    elif args.tables and args.reference and not (args.letter or args.pool):
        study = dict(
            real=development(args.root, args.tables, read(args.reference)),
            pilots=pilots(args.root),
        )
    else:
        parser.error("provide either --pool and --letter, or --tables and --reference")
    save(args.out, dict(diagnostic_only=True, **study))
