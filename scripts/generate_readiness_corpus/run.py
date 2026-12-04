"""Freeze a bounded corpus manifest before generation; retain every requested ID."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from recipes import FAMILIES, TASKS, recipe_for

from r0.modules import generation as g
from r0.modules import priors as p


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def plan(count):
    gallery = set(
        np.random.default_rng(0).choice(count, size=min(50, count), replace=False).tolist()
    )
    entries = []
    for index in range(count):
        block = index // 21
        entry = {
            "id": f"task-{index:04}",
            "archive": f"tasks/task-{index:04}.zip",
            "task_id": index,
            "family": FAMILIES[(index // 3) % 7],
            "task_type": TASKS[index % 3],
            "seed": 290000 + index,
            "features": 2 if index in gallery else (2, 8, 32)[block % 3],
            "depth": (2, 4)[(block // 3) % 2],
            "hidden_width": (8, 16)[(block // 3) % 2],
            "regime": ("lower-noise", "higher-noise")[(block // 6) % 2],
            "gallery_slot": index in gallery,
        }
        entries.append(entry)
    return {
        "version": "offline-readiness-request-v1",
        "tasks": entries,
        "corpus": "finite-r0-readiness-v2",
        "gallery_seed": 0,
        "counts": {
            key: dict(Counter(str(row[key]) for row in entries))
            for key in ("family", "task_type", "features", "depth", "hidden_width", "regime")
        },
        "source_equivalence": "NOT_VERIFIED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000, choices=range(1, 1001))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "tasks").mkdir()
    manifest = plan(args.count)
    manifest["source"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest["driver_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(__file__).parent.glob("*.py")
    }
    write(args.out / "request.json", manifest)
    states = {entry["id"]: {"status": "PENDING"} for entry in manifest["tasks"]}
    write(args.out / "generation.json", {"requested": args.count, "states": states})
    print(
        json.dumps(
            {"frozen_manifest": str(args.out / "request.json"), "counts": manifest["counts"]}
        ),
        flush=True,
    )
    shapes = {}
    for entry in manifest["tasks"]:
        key = tuple(
            entry[k] for k in ("family", "task_type", "features", "depth", "hidden_width", "regime")
        )
        if key in shapes:
            continue
        try:
            recipe_for(entry)
            shapes[key] = {"shape": key, "status": "ADMITTED"}
        except Exception as error:
            shapes[key] = {
                "shape": key,
                "status": "REJECTED",
                "error": f"{type(error).__name__}: {error}",
            }
    write(args.out / "preflight.json", {"shapes": list(shapes.values())})
    if any(row["status"] == "REJECTED" for row in shapes.values()):
        print("Authored shape preflight rejected; all requested tasks remain PENDING", flush=True)
        return 1
    for entry in manifest["tasks"]:
        started = time.perf_counter()
        try:
            recipe, metadata = recipe_for(entry)
            task = p.generate_task(recipe, seed=entry["seed"], task_id=entry["task_id"])
            write(args.out / "tasks" / (entry["id"] + ".construction.json"), metadata)
            path = args.out / entry["archive"]
            g.save_group(path, [(entry["task_id"], task)], max_bytes=16 * 1024**2)
            state = {
                "status": "SAVED",
                "source_task_id": task.source_task_id,
                "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        except Exception as error:
            state = {"status": "FAILED", "error": f"{type(error).__name__}: {error}"}
        state["construction_generation_archive_seconds"] = time.perf_counter() - started
        states[entry["id"]] = state
        write(args.out / "generation.json", {"requested": args.count, "states": states})
        print(json.dumps({"id": entry["id"], **state}), flush=True)
    counts = dict(Counter(state["status"] for state in states.values()))
    write(
        args.out / "summary.json",
        {
            "requested": args.count,
            "counts": counts,
            "training_consumed": 0,
            "source_equivalence": "NOT_VERIFIED",
        },
    )
    return int(counts.get("FAILED", 0) != 0)


if __name__ == "__main__":
    raise SystemExit(main())
