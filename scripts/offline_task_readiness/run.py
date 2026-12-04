"""Inspect saved synthetic tasks; never filter or train a foundation model."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from probe import measure
from report import render_gallery, summarize

from r0.modules import generation as g


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_manifest(path):
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("manifest exceeds 2 MiB")
    document = json.loads(path.read_text())
    entries = document.get("tasks")
    if (
        document.get("version") != "offline-readiness-request-v1"
        or not isinstance(entries, list)
        or not 1 <= len(entries) <= 1000
    ):
        raise ValueError("manifest requires 1..1000 explicit task requests")
    ids, identities = set(), set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", entry["id"])
        ):
            raise ValueError("task IDs must be bounded safe unique names")
        if (
            type(entry.get("task_id")) is not int
            or entry["task_id"] < 0
            or not isinstance(entry.get("archive"), str)
        ):
            raise ValueError("each request needs archive and nonnegative task_id")
        archive = (path.parent / entry["archive"]).resolve()
        identity = (str(archive), entry["task_id"])
        if entry["id"] in ids or identity in identities:
            raise ValueError("duplicate requested task identity")
        ids.add(entry["id"])
        identities.add(identity)
        entry["archive"] = str(archive)
    return document


def load_requested(entry):
    path = Path(entry["archive"])
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("archive exceeds 64 MiB")
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 128 * 1024**2:
            raise ValueError("expanded archive exceeds 128 MiB")
    receipt = g.verify_group(path)
    if entry["task_id"] not in receipt.task_ids:
        raise ValueError("requested task missing from archive receipt")
    for task_id, task in zip(receipt.task_ids, g.load_group(path), strict=True):
        if task_id == entry["task_id"]:
            return task, hashlib.sha256(path.read_bytes()).hexdigest()
    raise ValueError("requested task missing from archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=128)
    parser.add_argument("--holdout-rows", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (
        2 <= args.train_rows <= 480
        and 2 <= args.holdout_rows <= 256
        and args.train_rows + args.holdout_rows <= 512
        and 0 <= args.seed < 2**32
    ):
        parser.error("invalid bounded fold sizes or seed")
    manifest = read_manifest(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "tasks").mkdir()
    entries = manifest["tasks"]
    states = {entry["id"]: "PENDING" for entry in entries}
    write(args.out / "progress.json", {"requested": len(entries), "states": states})
    selected = set(
        np.random.default_rng(args.seed)
        .choice(len(entries), size=min(50, len(entries)), replace=False)
        .tolist()
    )
    write(
        args.out / "request.json",
        {
            **manifest,
            "train_rows": args.train_rows,
            "holdout_rows": args.holdout_rows,
            "seed": args.seed,
            "gallery_selected_ids": [e["id"] for i, e in enumerate(entries) if i in selected],
        },
    )
    rows, cards = [], []
    for index, entry in enumerate(entries):
        started = time.perf_counter()
        row = {
            "id": entry["id"],
            "archive": entry["archive"],
            "task_id": entry["task_id"],
            "status": "FAILED",
        }
        card = {"id": entry["id"], "status": "UNAVAILABLE", "reason": "task report failed"}
        try:
            task, digest = load_requested(entry)
            row.update(
                source_task_id=task.source_task_id, archive_sha256=digest, task_type=task.task_type
            )
            report = measure(task, args.train_rows, args.holdout_rows, args.seed)
            row.update(
                report, status="REPORTED", source_task_id=task.source_task_id, archive_sha256=digest
            )
            if index in selected:
                if task.inputs.shape[1] == 2:
                    context = task.context_indices[:512]
                    x = task.inputs[context].numpy()
                    card.update(
                        status="AVAILABLE",
                        reason=None,
                        inputs=[[None if np.isnan(v) else float(v) for v in line] for line in x],
                        targets=task.targets[context].tolist(),
                    )
                else:
                    card["reason"] = "not_two_dimensional"
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            card["reason"] = row["error"]
        row["load_preprocess_fit_report_seconds"] = time.perf_counter() - started
        write(args.out / "tasks" / (entry["id"] + ".json"), row)
        states[entry["id"]] = row["status"]
        write(args.out / "progress.json", {"requested": len(entries), "states": states})
        rows.append(row)
        if index in selected:
            cards.append(card)
        print(json.dumps({k: row[k] for k in ("id", "status")}), flush=True)
    gallery = {
        "requested": len(selected),
        "available": sum(c["status"] == "AVAILABLE" for c in cards),
        "selection": "uniform requested IDs before loading or fitting; no replacement",
    }
    report = summarize(rows, len(entries), gallery)
    report.update(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        verifier_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
        python=platform.python_version(),
        platform=platform.platform(),
        versions={
            name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "lightgbm")
        },
    )
    write(args.out / "summary.json", report)
    render_gallery(args.out / "gallery.html", cards)
    write(
        args.out / "hashes.json",
        {
            str(p.relative_to(args.out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(args.out.rglob("*"))
            if p.is_file()
        },
    )
    print(json.dumps(report))
    return int(report["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
