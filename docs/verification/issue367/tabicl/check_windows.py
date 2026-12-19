"""Audit disjoint row use, support screens and optimizer exposure across a schedule."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import nominal, tabicl_train, training_windows
from mixture367.context_screen import screen
from mixture367.tabicl_reference import coverage
from paired_audit import optimizer_steps
from plan_mixtures import DRAWS


def partition_evidence(source, labels, pieces):
    """Match the actual windows back to the archived row IDs, features and targets."""
    positions = {key: i for i, key in enumerate(source.row_ids)}
    if len(positions) != 4096 or source.context_count != 3072 or len(labels) != 1024:
        raise ValueError("unexpected physical row count")
    all_ids = []
    contexts = set(source.context_targets) if source.classes else None
    for part, targets in pieces:
        ids = [positions.get(key, -1) for key in part.row_ids]
        if (
            len(ids) != 1024
            or part.context_count != 768
            or min(ids) < 0
            or max(ids[:768]) >= 3072
            or min(ids[768:]) < 3072
            or part.classes != source.classes
            or part.features != source.features
            or part.strings != source.strings
            or part.task_type != source.task_type
            or not np.array_equal(part.values, source.values[ids], equal_nan=True)
            or not np.array_equal(part.tags, source.tags[ids])
            or part.context_targets != tuple(source.context_targets[i] for i in ids[:768])
            or targets != tuple(labels[i - 3072] for i in ids[768:])
            or (contexts and set(part.context_targets) != contexts)
            or (contexts and set(targets) - set(source.classes))
        ):
            raise ValueError("row, column, class or target changed across the split")
        all_ids.extend(ids)
    if len(all_ids) != 4096 or len(set(all_ids)) != 4096:
        raise ValueError("duplicated or missing row")


def check_support(view):
    n = view.context_count
    if screen(
        view.values[:n],
        view.tags[:n],
        view.strings,
        view.context_targets,
        n,
        bool(view.classes),
        aliases=True,
    ):
        raise ValueError("shortcut on observed support")


def audit(pool, run, baseline):
    data = read(run / "audit.json")
    spec = data["spec"]
    plan = read(run / "schedule.json")
    rows = plan["training"]
    if (
        data["schedule"] != plan
        or data["schedule_sha256"] != schedules.digest(plan)
        or plan["support_screen"] != "windows-v1"
        or spec["support_screen"] != plan["support_screen"]
    ):
        raise ValueError("changed schedule")
    sources = training_windows.sources(rows, spec)
    mixed = spec["mixture"] != ",".join(schedules.ARMS)
    if mixed:
        from mixture367 import modal_reference

        chosen = [
            counts
            for name, counts in DRAWS.items()
            for letter in ("a", "b")
            if modal_reference.spec(f"v2-{name}-{letter}") == spec
        ]
        if len(chosen) != 1 or Counter(r["arm"] for r in sources) != chosen[0]:
            raise ValueError("unexpected source proportions")
    held = ("validation", "balanced_validation", "test")
    if any(plan[split] != baseline[split] for split in held):
        raise ValueError("changed held-out membership")
    seen = {r["source_sha256"] for key in held for r in plan[key]}
    replaced = 0
    by_arm = Counter()
    for row, old in zip(sources, baseline["training"], strict=True):
        key = row["source_sha256"]
        if key in seen or row["block"] not in range(86, 94):
            raise ValueError("held-out or repeated physical source")
        seen.add(key)
        if not mixed and any(row[k] != old[k] for k in ("arm", "task_type")):
            raise ValueError("different source arm or task")
        replaced += int(row != old)
        by_arm[row["arm"]] += 1
    stats = trace(pool, data, sources)
    return dict(
        schedule_sha256=stats["schedule_sha256"],
        seed=stats["seed"],
        baseline_sha256=schedules.digest(baseline),
        training_order=stats["training_order"],
        steps_with_task=stats["steps_with_task"],
        physical=stats["physical"],
        by_arm=by_arm,
        **({"changed_positions": replaced} if mixed else {"replaced": replaced}),
        rejections=Counter(r["reason"] for r in plan["rejected"]),
        coverage=stats["coverage"],
        training_counts=stats["training_counts"],
    )


def trace(pool, data, sources):
    """Reconstruct the physical inputs, counts and interval exposure from training views."""
    spec, plan = data["spec"], data["schedule"]
    rows = plan["training"]
    positions = {(row["source_sha256"], row["window"]): i for i, row in enumerate(rows)}
    inputs = Counter()
    tasks = [""] * len(rows)
    for i, row in enumerate(sources, 1):
        key = row["source_sha256"]
        source, y = tabicl_train.sample(pool, row, 3072, 1024)
        pieces = list(training_windows.views(source, y, range(4)))
        partition_evidence(source, y, pieces)
        for window, (view, labels) in enumerate(pieces):
            position = positions[key, window]
            check_support(view)
            view, labels = nominal.training_view(view, labels, position, spec)
            if view.classes and set(labels) - set(view.classes):
                raise ValueError("unknown query class")
            coverage(inputs, view)
            tasks[position] = "cross_entropy" if view.classes else "pinball_per_quantile"
        if not i % 500:
            print(f"physical={i}/{len(sources)} checked_windows={i * 4}", flush=True)
    if (
        dict(inputs) != data["training_views"]
        or len(sources) != data["distinct_training_tables"]
        or not all(tasks)
        or inputs["context_rows"] + inputs["queries"] != len(sources) * 4096
    ):
        raise ValueError("input counts differ from preflight")
    counts = {}
    batch = plan["batch"]
    for end in range(spec["interval"], spec["steps"] + 1, spec["interval"]):
        counts[str(end)] = dict(Counter(tasks[(end - spec["interval"]) * batch : end * batch]))
    return dict(
        schedule_sha256=data["schedule_sha256"],
        seed=spec["seed"],
        training_order=tabicl_train.training_order(rows),
        steps_with_task=optimizer_steps(plan),
        physical=len(sources),
        coverage=inputs,
        training_counts=counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, audit(args.pool, args.run, read(args.baseline / "schedule.json")))
