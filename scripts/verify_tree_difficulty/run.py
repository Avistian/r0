"""Retain bounded matched-row tree responses and context-only learnability controls."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from cases import FAMILIES, construct
from probe import measure, verify_query_independence
from view import surface_view

from r0.modules import generation as g
from r0.modules import priors as p


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in range(args.seeds):
        matched = None
        for family in FAMILIES:
            directory = args.out / f"{seed:02}-{family}"
            directory.mkdir()
            try:
                started = time.perf_counter()
                task, metadata, grid, response = construct(family, seed)
                seconds = time.perf_counter() - started
                if matched is None:
                    matched = task.inputs
                if not torch.equal(task.inputs, matched):
                    raise AssertionError("family input rows do not match")
                report = measure(task)
                verify_query_independence(task, report)
                g.save_group(directory / "task.zip", [(29, task)], max_bytes=8 * 1024**2)
                reopened = next(g.load_group(directory / "task.zip"))
                replay = p.generate_task(
                    p.recipe_from_dict(json.loads(reopened.recipe_json)["recipe"]),
                    seed=seed,
                    task_id=29,
                )
                if not torch.equal(task.inputs, replay.inputs) or not torch.equal(
                    task.targets, replay.targets
                ):
                    raise AssertionError("saved recipe replay changed rows or targets")
                surface_view(directory / "surface.html", family, grid, response)
                write(directory / "mechanism.json", metadata)
                write(directory / "context-report.json", report)
                write(
                    directory / "surface.json",
                    {
                        "inputs": grid.tolist(),
                        "response": response.tolist(),
                        "meaning": "noiseless mechanism; pure-noise conditional mean zero",
                    },
                )
                if family == "oblivious-xor":
                    expected = torch.where((grid[:, 0] > 0) != (grid[:, 1] > 0), 1.0, -1.0)
                    if not torch.equal(response, expected):
                        raise AssertionError(
                            "XOR response differs from independent Boolean formula"
                        )
                if report["status"] != "available":
                    raise AssertionError(report["reason"])
                row = {
                    "seed": seed,
                    "family": family,
                    "status": "PASS",
                    "construction_task_surface_seconds": seconds,
                    "difficulty_ppm": report["difficulty_ppm"],
                    "tree_context_skill": report["tree_comparator"]["skill_over_context_mean"],
                    "tree_mse": report["tree_comparator"]["mse"],
                    "constant_mse": report["tree_comparator"]["constant_mse"],
                    "query_independence": True,
                    "archive_replay": True,
                    "requested_depth": metadata.get("requested_depth"),
                    "realized_depth": metadata.get("realized_depth"),
                    "leaves": metadata.get("leaves"),
                }
            except Exception as error:
                row = {
                    "seed": seed,
                    "family": family,
                    "status": "FAIL",
                    "error": f"{type(error).__name__}: {error}",
                }
                write(directory / "failure.json", row)
            results.append(row)
            print(json.dumps(row), flush=True)
    fields = sorted(set().union(*(row.keys() for row in results)))
    with (args.out / "matrix.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "protocol": "tree-context-difficulty-v1",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "verifier_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
        "proposed": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
        "training_consumed": 0,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: importlib.metadata.version(name) for name in ("numpy", "torch", "scikit-learn")
        },
        "policy": "report-only; no query-based selection or task filtering",
        "source_equivalence": "NOT_VERIFIED",
        "downstream_benefit": "NOT_MEASURED",
        "families": {
            family: {
                "available": len(rows),
                "mean_tree_context_skill": float(np.mean([r["tree_context_skill"] for r in rows]))
                if rows
                else None,
                "min_tree_context_skill": min(r["tree_context_skill"] for r in rows),
                "max_tree_context_skill": max(r["tree_context_skill"] for r in rows),
                "mean_difficulty_ppm": float(np.mean([r["difficulty_ppm"] for r in rows]))
                if rows
                else None,
            }
            for family in FAMILIES
            if (rows := [r for r in results if r["family"] == family and r["status"] == "PASS"])
        },
    }
    write(args.out / "summary.json", summary)
    write(
        args.out / "hashes.json",
        {
            str(p.relative_to(args.out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(args.out.rglob("*"))
            if p.is_file()
        },
    )
    print(json.dumps(summary))
    return int(summary["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
