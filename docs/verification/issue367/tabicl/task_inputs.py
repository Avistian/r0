"""Cross the learner's effective task with feature types, missing values and class balance."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from category_origins import source_masks
from check_imbalance import fraction
from compare_reference import IDENTITY, digest, official
from context_study import read
from encoding_study import save
from graph_pool import published
from graph_profile import earlier
from mixture367 import mixture_schedule, tabicl_train, training_windows
from mixture367.evaluate_arena import PANEL
from official_reference import no_network

from r0.modules import comparison

DOC = Path(__file__).parent
TASKS = ("binary", "multiclass", "regression")


def encode(view, categories):
    """Count distinct nonmissing values only among labeled rows."""
    levels = []
    if hasattr(view, "values"):
        missing = bool(np.any(view.tags == 0))
        for j in categories:
            tags = view.tags[:, j]
            n = view.context_count
            if np.any((tags != 3) & (tags != 0)):
                raise ValueError("unexpected category encoding")
            column = view.values[:, j]
            support = set(column[:n][tags[:n] == 3])
            levels.append((len(support), bool(set(column[n:][tags[n:] == 3]) - support)))
    else:
        missing = any(v is None for row in (*view.context, *view.queries) for v in row.values)
        for j in categories:
            support = {r.values[j] for r in view.context} - {None}
            query = {r.values[j] for r in view.queries} - {None}
            levels.append((len(support), bool(query - support)))
    return levels, missing


def describe(view, origins=None):
    """One view is counted once. Graph origins apply only to numeric upstream deliveries."""
    width = len(view.features)
    categories = [j for j, f in enumerate(view.features) if f.kind == "categorical"]
    if origins is not None and (categories or len(origins) != width or set(origins) - {"C", "N"}):
        raise ValueError("mismatched feature origins")
    known = len(categories) if origins is None else origins.count("C")
    levels, missing = encode(view, categories)
    binary = view.task_type == "binary"
    ratio = fraction(view) if binary else None
    if view.task_type not in TASKS or not width:
        raise ValueError("unknown task or empty input")
    counts = Counter(
        tables=1,
        features=width,
        categorical_features=len(categories),
        categorical_tables=int(bool(categories)),
        known_categories=known,
        known_category_tables=int(known > 0),
        mixed_tables=int(0 < len(categories) < width),
        with_missing=int(missing),
        categorical_with_missing=int(missing and bool(categories)),
        wide_above_64=int(width > 64),
        wide_above_256=int(width > 256),
        above_32=sum(n > 32 for n, _ in levels),
        tables_above_32=int(any(n > 32 for n, _ in levels)),
        above_256_levels=int(any(n > 256 for n, _ in levels)),
        with_unseen_level=int(any(v for _, v in levels)),
        queries=len(view.query_ids),
        context_rows=len(view.context_targets),
    )
    if ratio is not None:
        counts.update(
            below_20pct=int(ratio < 0.2),
            below_10pct=int(ratio < 0.1),
            categorical_below_20pct=int(bool(categories) and ratio < 0.2),
        )
    return counts


def totals(groups):
    if set(groups) != set(TASKS) or any(t["tables"] <= 0 for t in groups.values()):
        raise ValueError("missing task")
    total = Counter()
    for task, stats in groups.items():
        total.update(stats)
        total[task] = stats["tables"]
    return total


def check(groups, expected):
    counts = totals(groups)
    wrong = [k for k, v in expected.items() if counts.get(k) != v]
    if wrong:
        raise ValueError(f"unmatched coverage {wrong}")


def development(root, tables, reference):
    if reference["frozen_primary"] is not None:
        raise ValueError("development inputs only")
    _, records, _ = official(root / "official" / "single", reference)
    data = {t: Counter() for t in TASKS}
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
            raise ValueError("different development inputs")
        data[view.task_type].update(describe(view))
    check(
        data,
        dict(
            tables=48, queries=40837, features=1578, categorical_tables=33, categorical_features=524
        ),
    )
    return dict(
        split="development", panel_sha256=reference["panel_sha256"], tasks=data, all=totals(data)
    )


def synthetic(pool, records, masks=None, *, size=10000):
    groups = {t: Counter() for t in TASKS}
    seen = set()
    for i, row in enumerate(records, 1):
        key = row["identity"]
        if key in seen:
            raise ValueError("duplicate table")
        seen.add(key)
        mask = None
        if masks is not None and row["arm"] != "equal-weight":
            mask = masks[key]
        full, labels = tabicl_train.sample(pool, row, 3072, 1024)
        if len(full.features) != row["active"]:
            raise ValueError("different support width")
        for view, _ in training_windows.views(full, labels, range(4)):
            if view.task_type != full.task_type or view.features != full.features:
                raise ValueError("changed task or schema in a training window")
            groups[view.task_type].update(describe(view, mask))
        if i % 500 == 0 or i == len(records):
            print(f"tables={i}/{len(records)}", flush=True)
    check(groups, dict(tables=4 * size, context_rows=3072 * size, queries=1024 * size))
    return groups


def baseline(root, pool, letter):
    label = f"paper-v2-10000-{letter}"
    run = root.parent / label
    if (run / "interrupted").is_dir():
        run /= "interrupted"
    plan = read(run / "schedule.json")
    spec = read(run / "audit.json")["spec"]
    prior = read(DOC / f"{label}-windows.json")
    key = mixture_schedule.digest(plan)
    provenance = DOC / "category-origins-mixtures.json"
    old = read(provenance)
    expected = old["windows"]["10000"][letter]
    if (
        key != prior["schedule_sha256"]
        or key != expected["schedule_sha256"]
        or spec["seed"] != prior["seed"]
    ):
        raise ValueError("different training schedule")
    masks, _, proof = source_masks(root, pool, old["evidence"]["header"]["parts"])
    if old["evidence"] != proof:
        raise ValueError("different graph provenance")
    groups = synthetic(pool, training_windows.sources(plan["training"], spec), masks)
    known = expected["original"]["graph_category"] + expected["original"]["equal_category"]
    check(
        groups,
        dict(
            **prior["coverage"],
            known_categories=4 * known,
            known_category_tables=4 * expected["tables"]["original_generated_or_typed"],
        ),
    )
    return dict(
        split="synthetic training",
        seed=spec["seed"],
        schedule_sha256=key,
        origins_sha256=digest(provenance),
        tasks=groups,
        all=totals(groups),
    )


def fresh(root, pilot=False):
    if pilot:
        pool = root / "graph-extended-1"
        records, source = earlier(pool)
        rows = [r for r, _ in records]
        receipt = read(pool.with_suffix(".json"))
        path = root / "graph-values-extended-1.json"
        identity = dict(selection_sha256=source)
    else:
        pool = root / "typed-10000"
        receipt, rows = published(pool)
        source = receipt["index_sha256"]
        path = root / "graph-values-10000.json"
        identity = dict(index_sha256=source)
    values = read(path)
    if values["source_sha256"] != source:
        raise ValueError("different graph draw")
    groups = synthetic(pool, rows, size=384 if pilot else 10000)
    for task, data in groups.items():
        original = values["tasks"][task]
        checks = dict(
            views="tables",
            typed_views="categorical_tables",
            columns="features",
            category_columns="categorical_features",
            queries="queries",
            above_32="above_32",
        )
        if task == "binary":
            checks["minority_below_20pct"] = "below_20pct"
        if any(original.get(k, 0) != data[v] for k, v in checks.items()):
            raise ValueError(f"unmatched packed {task} windows")
    accepted = receipt["accepted"]
    check(
        groups,
        dict(
            with_missing=0,
            categorical_tables=4 * accepted["categorical_tables"],
            categorical_features=4 * accepted["categorical_features"],
            below_20pct=accepted["below_20pct"],
            below_10pct=accepted["below_10pct"],
        ),
    )
    return dict(
        split="synthetic training",
        **identity,
        packed_sha256=digest(path),
        tasks=groups,
        all=totals(groups),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tables", type=Path)
    group.add_argument("--pool", type=Path)
    group.add_argument("--fresh", action="store_true")
    group.add_argument("--pilot", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--letter", choices=("a", "b"))
    args = parser.parse_args()
    if bool(args.tables) != bool(args.reference) or bool(args.pool) != bool(args.letter):
        parser.error("supply the reference with tables and the letter with an original pool")
    if args.tables:
        result = development(args.root, args.tables, read(args.reference))
    elif args.pool:
        result = baseline(args.root, args.pool, args.letter)
    else:
        result = fresh(args.root, args.pilot)
    save(args.out, dict(diagnostic_only=True, **result))
