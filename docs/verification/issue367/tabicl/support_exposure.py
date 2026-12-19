"""Count code states in the actual 32-level packing of scheduled training and development views."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

import torch
from category_slices import PANEL, tally
from mixture367 import (
    context_training,
    modal_reference,
    replacement,
    tabicl_train,
    training_windows,
)
from mixture367.mixture_schedule import digest
from official_reference import no_network

from r0.modules import comparison, model

TASKS = ("binary", "multiclass", "regression")
COLUMNS = (
    "tables",
    "minority_under_20",
    "categorical_tables",
    "categorical_features",
    "tables_over_capacity",
    "columns_over_capacity",
    "query_cells",
    "missing",
    "unknown",
    "pooled",
    "retained",
)
PARENTS = ("v2-search-repeat-a", "v2-search-repeat-b")


def verify(plan, spec, label):
    if spec != modal_reference.spec(label) or "observation" in spec:
        raise ValueError("different input treatment")
    if label in PARENTS:
        pin = context_training.PINS[spec["seed"]]["schedule"]
    else:
        name, pins, _, _ = context_training.binding(spec)
        if name != label:
            raise ValueError("different condition")
        pin = pins[spec["context_policy"]]
    if digest(plan) != pin or len(plan["training"]) != spec["steps"] * spec["batch"]:
        raise ValueError("changed schedule")


def history(runs, label):
    path = runs / ("paper-" + label)
    while (path / "continuation").is_dir():
        path = path / "continuation"
    plan = json.loads((path / "schedule.json").read_bytes())
    spec = json.loads((path / "audit.json").read_bytes())["spec"]
    verify(plan, spec, label)
    return spec, plan


def equal_questions(a, b):
    # Vocabulary order changes the class numbering but cannot affect categorical features.
    def keys(plan):
        return Counter(
            (r["sha256"], r["window"], r.get("context_windows", 1)) for r in plan["training"]
        )

    if keys(a) != keys(b):
        raise ValueError("different source bytes or row windows")


def examples(pool, plan, spec, limit=None):
    rows = plan["training"]
    if "context_policy" in spec:
        for i, row in enumerate(islice(rows, limit)):
            view, _ = tabicl_train.sample(pool, row, row["context_windows"] * 768, 256)
            yield i, view
    else:
        stream = training_windows.preflight(rows, pool, spec, tabicl_train.sample)
        for i, view, _ in islice(stream, limit):
            yield i, view


def count(views, config, size):
    groups = {name: Counter() for name in TASKS}
    seen = set()
    for i, view in views:
        if i in seen:
            raise ValueError("duplicate training position")
        seen.add(i)
        group = groups[view.task_type]
        tally(group, view, config)
        if view.task_type == "binary":
            n = min(view.context_targets.count(c) for c in view.classes)
            group["minority_under_20"] += int(5 * n < view.context_count)
        if len(seen) % 1000 == 0:
            print(f"packed={len(seen)}/{size}", flush=True)
    if seen != set(range(size)):
        raise ValueError("incomplete set of views")
    for group in groups.values():
        if group["tables"] == 0 or group["query_cells"] != sum(group[k] for k in COLUMNS[-4:]):
            raise ValueError("incomplete code census")
    return groups


def development(tables, cfg):
    views = (
        (i, comparison.arena_table(tables, entry).episode.predictor_view())
        for i, entry in enumerate(comparison.arena_panel(PANEL))
    )
    groups = count(views, cfg, 48)
    original = Path(__file__).with_name("evaluation-categories.json")
    expected = Counter(json.loads(original.read_bytes())["development"])
    expected["minority_under_20"] = 16
    if sum(groups.values(), Counter()) != expected:
        raise ValueError("unmatched development counts")
    return groups


def run(label, runs, pool, tables, out):
    torch.set_num_threads(1)
    cfg = model.LearnerConfig.a100(scale="small", max_features=512)
    if cfg.category_capacity != 32:
        raise ValueError("different vocabulary limit")
    if label == "development":
        if not tables or runs or pool:
            raise ValueError("specify only development inputs")
        result = development(tables, cfg)
    else:
        if tables or not runs or not pool:
            raise ValueError("specify only synthetic inputs")
        key = PARENTS[0] if label == "start" else label
        spec, plan = history(runs, key)
        if label == "start":
            equal_questions(plan, history(runs, PARENTS[1])[1])
        result = count(examples(pool, plan, spec), cfg, len(plan["training"]))
        totals = sum(result.values(), Counter())
        if totals["query_cells"] != 256 * totals["categorical_features"] or [
            result[t]["tables"] for t in TASKS
        ] != [n * (4 if label == "start" else 1) for n in (3334, 3333, 3333)]:
            raise ValueError("different scheduled task or question counts")
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["label", "task", *COLUMNS])
        for task, row in result.items():
            writer.writerow([label, task, *(row[k] for k in COLUMNS)])
    print("verified", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.addaudithook(no_network)
    names = ("development", "start", *context_training.CONDITIONS, *replacement.CONDITIONS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=names, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
