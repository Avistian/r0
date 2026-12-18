"""How many distinct numerical responses do the regression contexts actually supply?"""

import argparse
import sys
from pathlib import Path

import numpy as np
from compare_reference import IDENTITY, digest
from context_study import SEEDS, read
from encoding_study import save
from graph_limits import support_counts
from mixture367 import tabicl_train, training_windows
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from row_matches import DOC, control_sources

from r0.modules import comparison


def counts(y):
    f = y.astype(np.float32)
    if not np.isfinite(f).all():
        raise ValueError("nonfinite target on conversion")
    return dict(values=int(np.unique(y).size), fp32=int(np.unique(f).size))


def partition(view):
    if view.task_type != "regression" or view.classes:
        raise ValueError("regression only")
    labels = np.asarray(view.context_targets, dtype=np.float64)
    groups = training_windows.partition(labels, ())
    return counts(labels), [counts(labels[g]) for g in groups]


def stats(values):
    return dict(
        n=len(values),
        **support_counts(values, "fp32"),
        fewer_after_fp32=sum(r["values"] > r["fp32"] for r in values),
        reduced_to_two=sum(r["values"] > 2 and r["fp32"] == 2 for r in values),
    )


def original(root, pool, letter):
    key, seed, sources = control_sources(root, letter)
    prior = read(DOC / f"task-inputs-{letter}.json")
    if seed != SEEDS[letter] or prior["schedule_sha256"] != key:
        raise ValueError("different source or seed")
    full, windows = [], []
    for r in sources:
        if r["task_type"] != "regression":
            continue
        view, _ = tabicl_train.sample(pool, r, 3072, 1024)
        raw, parts = partition(view)
        full.append(raw)
        windows.extend(parts)
        if len(full) % 512 == 0:
            print(f"control={letter} tables={len(full)}", flush=True)
    if len(windows) != prior["tasks"]["regression"]["tables"] or len(full) * 4 != len(windows):
        raise ValueError("incomplete regression sample")
    return dict(seed=seed, schedule_sha256=key, tables=stats(full), windows=stats(windows))


def development(tables, reference):
    if reference["panel_sha256"] != digest(PANEL) or reference["frozen_primary"] is not None:
        raise ValueError("development inputs only")
    full, short = [], []
    for spec, row in zip(comparison.arena_panel(PANEL), reference["rows"], strict=True):
        if row["task"] != "regression":
            continue
        episode = comparison.arena_table(tables, spec).episode
        view = episode.predictor_view()
        expected = dict(
            did=spec.did,
            task=view.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
        )
        if any(row[k] != expected[k] for k in IDENTITY[:4]) or view.classes:
            raise ValueError("different real regression context")
        full.append(counts(np.asarray(view.context_targets, dtype=np.float64)))
        if view.context_count == 3072:
            _, parts = partition(view)
            short.append(parts[0])
    if len(full) != 12 or not short:
        raise ValueError("incomplete real development panel")
    return dict(panel_sha256=reference["panel_sha256"], full=stats(full), first_window=stats(short))


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(
        args.out,
        dict(
            diagnostic_only=True,
            development=development(args.tables, read(args.reference)),
            synthetic_training={k: original(args.root, args.pool, k) for k in SEEDS},
        ),
    )
