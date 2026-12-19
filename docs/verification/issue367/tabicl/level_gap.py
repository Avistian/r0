"""Decompose the development gap using context features and previously scored predictions."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import context_results as trial
import numpy as np
from mixture367.evaluate_arena import PANEL
from official_reference import no_network

from r0.modules import comparison

GROUPS = ("none", "within", "beyond")


def contribution(tasks, flags, delta):
    """Retain the original weight of every dataset, including those outside the subgroup."""
    if (
        set(tasks) != set(trial.TASKS)
        or set(flags) - set(GROUPS)
        or tasks.shape != flags.shape
        or tasks.shape != delta.shape
        or not np.isfinite(delta).all()
    ):
        raise ValueError("unmatched tasks, groups or losses")
    rng = np.random.default_rng(36709)
    indices = [
        rng.choice(ids, size=(10000, len(ids)))
        for task in trial.TASKS
        if (ids := np.flatnonzero(tasks == task)).size
    ]

    def macro(values):
        return float(np.mean([values[tasks == t].mean() for t in trial.TASKS]))

    report = {"total": macro(delta)}
    for name in (*GROUPS, "remaining"):
        use = flags == name if name in GROUPS else flags != "beyond"
        values = np.where(use, delta, 0.0)
        draws = np.mean([values[idx].mean(axis=1) for idx in indices], axis=0)
        report[name] = dict(
            count=int(use.sum()),
            weight=macro(use),
            effect=macro(values),
            interval95=np.quantile(draws, (0.025, 0.975)).tolist(),
            by_task=[float(values[tasks == t].mean()) for t in trial.TASKS],
        )
    return report


def group(view):
    """Use only the original labeled inputs. No features from a question enter the group."""
    counts = [
        len({r.values[j] for r in view.context if r.values[j] is not None})
        for j, f in enumerate(view.features)
        if f.kind == "categorical"
    ]
    if not counts:
        return "none"
    return "beyond" if max(counts) > 32 else "within"


def run(tables):
    path = trial.ROOT / "context-errors.csv"
    tasks, scores = trial.scores(path, trial.ERRORS_SHA, trial.MODES)
    rows = trial.read(path, trial.ERRORS_SHA)
    pin = "47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0"
    if hashlib.sha256(PANEL.read_bytes()).hexdigest() != pin:
        raise ValueError("different panel")
    flags = []
    for item, row in zip(comparison.arena_panel(PANEL), rows, strict=True):
        view = comparison.arena_table(tables, item).episode.predictor_view()
        if (
            view.task_type != row["task"]
            or view.context_count != int(row["context"])
            or len(view.query_ids) != int(row["queries"])
        ):
            raise ValueError("different task or split")
        flags.append(group(view))
    if Counter(flags) != {"none": 15, "within": 23, "beyond": 10}:
        raise ValueError("different vocabulary census")
    return {
        label: contribution(tasks, np.asarray(flags), (scores["released"] - scores[label]).mean(1))
        for label in ("original", "fixed", "varied")
    }


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.tables)
    with args.out.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    for condition, data in result.items():
        print(condition, "gap", data["total"], "outside", data["remaining"]["effect"])
    print("verified", hashlib.sha256(args.out.read_bytes()).hexdigest())
