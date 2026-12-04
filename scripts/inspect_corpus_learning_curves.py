"""Freeze a corpus sample before context-only curves; retain paired losses and provenance."""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from r0.modules import generation as g


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def table(path: Path, rows: list[dict[str, Any]]) -> None:
    """Partition compact review tables under the repository byte guard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(rows[0])
    chunks: list[str] = []
    index = 0
    for row in rows:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=headers)
        if not chunks:
            writer.writeheader()
        writer.writerow(row)
        line = buffer.getvalue()
        if len(("".join(chunks) + line).encode()) > 18000:
            path.with_name(f"{path.stem}-{index:02d}.csv").write_text("".join(chunks))
            index += 1
            chunks = []
            header = io.StringIO()
            csv.DictWriter(header, fieldnames=headers).writeheader()
            chunks.append(header.getvalue())
        chunks.append(line)
    path.with_name(f"{path.stem}-{index:02d}.csv").write_text("".join(chunks))


def paired(report: dict[str, Any], task_type: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for repeat in range(report["protocol"]["repeats"]):
        folds = {f["train_size"]: f for f in report["folds"] if f["repeat"] == repeat}
        for metric in ("mean_loss", "balanced_error"):
            if metric == "balanced_error" and "classification" not in report.get(
                "loss_definition", ""
            ):
                continue
            for low, high in ((8, 32), (32, 128), (8, 128)):
                left, right = folds.get(low), folds.get(high)
                available = bool(left and right and metric in left and metric in right)
                if available:
                    assert left is not None
                    assert right is not None
                    assert left["holdout_rows"] == right["holdout_rows"]
                    assert left["fit_rows"] == right["fit_rows"][:low]
                records.append(
                    {
                        "repeat": repeat,
                        "metric": metric,
                        "from": low,
                        "to": high,
                        "status": "available" if available else "unavailable",
                        "gain": {
                            k: left[metric][k] - right[metric][k]
                            for k in ("constant", "linear", "forest")
                        }
                        if available and left and right
                        else None,
                    }
                )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("output must be fresh; preserve prior evidence")
    request = json.loads(args.request.read_text())
    tasks: list[dict[str, Any]] = request["tasks"]
    if len(tasks) != 1000 or len({t["id"] for t in tasks}) != 1000:
        raise ValueError("expected 1000 distinct source task IDs")
    selected = random.Random(202).sample(sorted(tasks, key=lambda t: t["id"]), 100)
    protocol = g.LearningCurveProtocol(
        train_sizes=(8, 32, 128), validation_rows=64, repeats=3, seed=202
    )
    manifest: dict[str, Any] = {
        "request_sha256": digest(args.request),
        "request_path": str(args.request.resolve()),
        "corpus": request["corpus"],
        "source": request["source"],
        "driver_sha256": request["driver_sha256"],
        "script_sha256": digest(Path(__file__)),
        "probe_source_sha256": digest(Path(g.probe_learning_curve.__code__.co_filename)),
        "selection": "Python random.Random(202).sample(sorted(tasks,key=id),100)",
        "selected": [{**t, "archive_sha256": digest(Path(t["archive"]))} for t in selected],
    }
    # This file is durable before the first probe fit. Never choose by observed outcomes.
    write(args.out / "selection.json", manifest)
    grouped: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    bindings: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    for entry in manifest["selected"]:
        try:
            archive = Path(entry["archive"])
            if digest(archive) != entry["archive_sha256"]:
                raise ValueError("archive changed after selection")
            loaded = list(g.load_group(archive))
            if len(loaded) != 1:
                raise ValueError("expected one source task per archive")
            task = loaded[0]
            if task.task_type != entry["task_type"] or task.inputs.shape[1] != entry["features"]:
                raise ValueError("source metadata disagrees with archive")
            identity = json.loads(task.recipe_json)
            if identity["seed"] != entry["seed"] or identity["task_id"] != entry["task_id"]:
                raise ValueError("source seed/task_id disagrees with archive")
            report = g.probe_learning_curve(task, protocol)
        except Exception as exc:
            write(
                args.out / "failure.json",
                {
                    "failed_id": entry["id"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "completed_ids": [r["id"] for r in retained],
                    "pending_ids": [
                        r["id"]
                        for r in manifest["selected"]
                        if r["id"] not in {v["id"] for v in retained} and r["id"] != entry["id"]
                    ],
                },
            )
            raise
        raw = args.out / "reports" / f"{entry['id']}.json"
        write(raw, report)
        gains = paired(report, task.task_type)
        folds = {(f["repeat"], f["train_size"]): f for f in report["folds"]}
        gaps: list[dict[str, Any]] = []
        for repeat in range(protocol.repeats):
            for size in protocol.train_sizes:
                fold = folds.get((repeat, size), {})
                losses = fold.get("mean_loss")
                gaps.append(
                    {
                        "repeat": repeat,
                        "train_size": size,
                        "linear_minus_forest": losses["linear"] - losses["forest"]
                        if losses
                        else None,
                        "class_coverage": fold.get("class_coverage"),
                    }
                )
        record = {
            "id": entry["id"],
            "source_task_id": task.source_task_id,
            "archive_sha256": entry["archive_sha256"],
            "report_sha256": digest(raw),
            "status": report["status"],
            "reason": report["reason"],
            "metadata": {
                k: entry[k]
                for k in ("family", "task_type", "features", "depth", "hidden_width", "regime")
            },
            "paired_gains": gains,
            "capacity_gaps": gaps,
            "unavailable_folds": [f for f in report["folds"] if f["status"] != "available"],
        }
        write(args.out / "paired" / f"{entry['id']}.json", record)
        retained.append(record)
        counts[report["status"]] += 1
        bindings.append({"id": entry["id"], "report_sha256": digest(raw)})
        # Never pool task types or loss definitions. Marginal groups are descriptive.
        axes = ["family", "features", "regime"]
        if entry["family"] in ("direct", "oblivious", "fitted"):
            axes.append("depth")
        if entry["family"] == "network":
            axes.append("hidden_width")
        for axis in axes:
            prefix = f"{entry['task_type']}|{axis}={entry[axis]}"
            for gain in gains:
                for learner in ("constant", "linear", "forest"):
                    value = gain["gain"][learner] if gain["gain"] is not None else None
                    grouped[
                        f"{prefix}|{gain['metric']}|{learner}|{gain['from']}->{gain['to']}"
                    ].append((entry["id"], value))
            for gap in gaps:
                grouped[f"{prefix}|mean_loss|linear_minus_forest|n={gap['train_size']}"].append(
                    (entry["id"], gap["linear_minus_forest"])
                )
        print(entry["id"], report["status"], flush=True)
    write(
        args.out / "summary.json",
        {
            "sample": 100,
            "population": 1000,
            "status_counts": counts,
            "selection_sha256": digest(args.out / "selection.json"),
            "report_bindings": bindings,
            "foundation_model_training_tasks": 0,
            "selection_policy_applied": False,
            "source_equivalence": "NOT_VERIFIED",
            "downstream_benefit": "NOT_MEASURED",
        },
    )
    summaries: dict[str, Any] = {}
    for key, observations in sorted(grouped.items()):
        available = [value for _, value in observations if value is not None]
        task_ids = sorted({identity for identity, _ in observations})
        summaries[key] = {
            "selected_task_ids": task_ids,
            "selected_tasks": len(task_ids),
            "requested_repeat_pairs": len(observations),
            "available_repeat_pairs": len(available),
            "mean": mean(available) if available else None,
            "minimum": min(available) if available else None,
            "maximum": max(available) if available else None,
        }
    write(args.out / "groups.json", summaries)

    packet = args.out / "review-packet"
    selection = manifest.pop("selected")
    table(packet / "selection.csv", selection)
    write(packet / "provenance.json", manifest)
    compact: list[dict[str, Any]] = []
    for record in retained:
        row = {k: record[k] for k in ("id", "source_task_id", "report_sha256", "status", "reason")}
        for metric in ("mean_loss", "balanced_error"):
            for low, high in ((8, 32), (32, 128), (8, 128)):
                pairs = [
                    p
                    for p in record["paired_gains"]
                    if p["metric"] == metric and p["from"] == low and p["to"] == high
                ]
                prefix = f"{metric}_{low}_{high}"
                row[prefix + "_requested"] = len(pairs)
                available = [p for p in pairs if p["gain"] is not None]
                row[prefix + "_available"] = len(available)
                for learner in ("linear", "forest"):
                    row[prefix + "_" + learner] = (
                        mean(p["gain"][learner] for p in available) if available else None
                    )
        for size in protocol.train_sizes:
            gaps_at_size = [
                p["linear_minus_forest"]
                for p in record["capacity_gaps"]
                if p["train_size"] == size and p["linear_minus_forest"] is not None
            ]
            row[f"gap_{size}_available"] = len(gaps_at_size)
            row[f"gap_{size}"] = mean(gaps_at_size) if gaps_at_size else None
        coverage = [p["class_coverage"] for p in record["capacity_gaps"] if p["class_coverage"]]
        row["classification_folds"] = len(coverage)
        row["missing_holdout_class_folds"] = sum(bool(p["absent_from_holdout"]) for p in coverage)
        row["single_class_fit_folds"] = sum(p["single_class_fit"] for p in coverage)
        row["unavailable_folds"] = len(record["unavailable_folds"])
        compact.append(row)
    table(packet / "tasks.csv", compact)
    memberships: dict[str, Any] = {}
    group_rows: list[dict[str, Any]] = []
    for key, summary in summaries.items():
        group = "|".join(key.split("|")[:2])
        memberships[group] = summary["selected_task_ids"]
        group_rows.append(
            {"key": key, **{k: v for k, v in summary.items() if k != "selected_task_ids"}}
        )
    table(packet / "groups.csv", group_rows)
    write(packet / "memberships.json", memberships)
    summary = json.loads((args.out / "summary.json").read_text())
    del summary["report_bindings"]
    write(packet / "summary.json", summary)


if __name__ == "__main__":
    main()
