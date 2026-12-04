"""Bounded explicit saved cohorts reuse authentic per-task quality diagnostics."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from r0.modules import generation as g
from r0.modules.explorer.lib.saved import inside


def inspect_rejection_cohort(output_dir: Path, data: dict[str, Any]):
    document = data.get("request_json")
    if type(document) is not str or len(document.encode()) > 2 * 1024**2:
        raise ValueError("cohort requires effective request JSON of at most 2 MiB")
    request = g.request_from_dict(json.loads(document))
    column = data.get("column", 0)
    if type(column) is not int or not 0 <= column <= 4095:
        raise ValueError("cohort feature column must be an integer in 0..4095")
    items = data.get("cohort")
    if type(items) is not list or not 1 <= len(cast(list[Any], items)) <= 4:
        raise ValueError("saved cohort requires one to four explicit task addresses")
    admitted: list[tuple[str, Path, int]] = []
    seen: set[tuple[Path, int]] = set()
    root = output_dir.resolve()
    size = 0
    for item in cast(list[Any], items):
        if type(item) is not dict or set(cast(dict[str, Any], item)) != {"archive", "task_id"}:
            raise ValueError("cohort address requires exactly archive and task_id")
        row = cast(dict[str, Any], item)
        name, identity = row["archive"], row["task_id"]
        if type(name) is not str or not name or Path(name).is_absolute():
            raise ValueError("cohort archive must be relative to the output directory")
        path = inside(root, root / name)
        if type(identity) is str and identity.isascii() and identity.isdecimal():
            identity = int(identity)
        if type(identity) is not int or not 0 <= identity < 2**63:
            raise ValueError("cohort task_id must be an exact nonnegative integer")
        if (path, identity) in seen:
            raise ValueError("duplicate cohort task address")
        seen.add((path, identity))
        for artifact in (path, path.with_suffix(".json")):
            artifact = inside(root, artifact)
            if artifact.is_file():
                size += artifact.stat().st_size
        if size > 16 * 1024**2:
            raise ValueError("cohort input archives exceed 16 MiB")
        admitted.append((name, path, identity))
    entries: list[dict[str, Any]] = []
    episodes: set[str] = set()
    reasons: Counter[str] = Counter()
    accepted = exhausted = first_rows = returned_rows = 0
    for name, path, identity in admitted:
        entry: dict[str, Any] = {"archive": name, "task_id": str(identity)}
        try:
            task = next(
                (
                    task
                    for task in g.load_group(path)
                    if json.loads(task.recipe_json)["task_id"] == identity
                ),
                None,
            )
            if task is None:
                raise ValueError("task identifier not found in saved archive")
            if task.episode_id in episodes:
                raise ValueError("duplicate cohort episode across saved archives")
            episodes.add(task.episode_id)
            record = json.loads(task.recipe_json)
            attempts = record.get("quality_retry", {}).get("attempts", [])
            if not attempts:
                raise ValueError("no retained source-quality retry receipt")
            if len(attempts) > 8 or len(task.inputs) > 1024:
                raise ValueError("cohort task exceeds eight retained attempts or 1024 rows")
            report = g.explain_requested_task(request, task, [0], column_start=column)
            entry.update(status="available", report={"status": "available", **report})
            accepted += int(report["accepted"])
            exhausted += int(report["exhausted"])
            first_rows += report["comparison"]["first_attempt"]["rows"]
            returned_rows += report["comparison"]["returned"]["rows"]
            reasons.update(a["reason"] for a in report["attempts"])
        except (ValueError, OSError) as error:
            if "duplicate cohort" in str(error):
                raise
            entry.update(status="unavailable", reason=str(error))
        entries.append(entry)
    inspected = accepted + exhausted
    total_attempts = sum(reasons.values())
    view = {
        "version": "explorer-rejection-cohort-v1",
        "entries": entries,
        "tasks": {
            "requested": len(entries),
            "inspected": inspected,
            "unavailable": len(entries) - inspected,
            "accepted": accepted,
            "exhausted": exhausted,
        },
        "attempts": {
            "total": total_attempts,
            "accepted": reasons.get("accepted", 0),
            "rejected": total_attempts - reasons.get("accepted", 0),
            "reasons": dict(sorted(reasons.items())),
        },
        "rows": {
            "first_context": first_rows,
            "returned_context": returned_rows,
            "basis": "sum across inspected tasks; no pooled value histogram",
        },
        "request_json": document,
        "column": column,
        "meaning": "Explicitly selected saved tasks, not a representative population. "
        "Accepted/exhausted task shares use inspected tasks; attempt reasons use all "
        "retained attempts of those tasks. Unavailable entries stay visible. "
        "Per-task histograms compare first attempted and returned context rows only, "
        "with independent axes and no cross-task category or feature pooling.",
        "unsupported": "All-discarded pooled distributions are unavailable through the "
        "public diagnostic report. Other rejected arrays are not shown. No filtering, "
        "policy change, new generation or training-consumption inference occurs.",
    }
    exact = json.dumps(view, sort_keys=True, allow_nan=False)
    if len(exact.encode()) > 8 * 1024**2:
        raise ValueError("cohort report exceeds 8 MiB")
    return {
        "rejection_cohort": json.loads(
            exact, parse_int=lambda s: str(s) if abs(int(s)) > 2**53 - 1 else int(s)
        ),
        "rejection_cohort_json": exact,
    }
