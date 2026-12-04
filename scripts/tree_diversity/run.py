"""Retain finite tree topology/occupancy/boundary evidence and every requested draw."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from metrics import fingerprint, measure

sys.path.insert(0, str(Path(__file__).parents[1]))
from tree_extremes_walkthrough import native

from r0.modules import generation as g
from r0.modules import priors as p


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(case: dict[str, Any], out: Path) -> dict[str, Any]:
    out.mkdir()
    plan = p.RecursiveForestPlan(
        source="r0-extension-v1",
        estimators=3,
        min_depth=case["depth"] if case["terminal"] == 0 else 0,
        max_depth=case["depth"],
        terminal_probability=case["terminal"],
        task=case["task"],
        classes=3 if case["task"] == "classification" else 0,
        leaf_mean=() if case["task"] == "classification" else (0.0,),
        leaf_scale=() if case["task"] == "classification" else (1.0,),
        class_assignment="random-start-cycle" if case["task"] == "classification" else "none",
        tie_break="smallest" if case["task"] == "classification" else "none",
    )
    start = time.perf_counter()
    sampled = p.sample_recursive_forest(plan, rng=np.random.default_rng(case["seed"]))
    construction_seconds = time.perf_counter() - start
    forest = sampled.forests[0]
    write(out / "construction.json", asdict(sampled))
    recipe = native(forest)
    recipe = replace(recipe, task=replace(recipe.task, rows=128, context_rows=96))
    start = time.perf_counter()
    task = p.generate_task(recipe, seed=41, task_id=29)
    generation_seconds = time.perf_counter() - start
    start = time.perf_counter()
    report = measure(forest, task.inputs.numpy().astype(np.float64))
    evaluation_report_seconds = time.perf_counter() - start
    start = time.perf_counter()
    g.save_group(out / "task.zip", [(29, task)], max_bytes=8 * 1024**2)
    loaded = next(g.load_group(out / "task.zip"))
    replay = p.generate_task(
        p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"]), seed=41, task_id=29
    )
    replay_matches = torch.equal(replay.inputs, task.inputs) and torch.equal(
        replay.targets, task.targets
    )
    archive_seconds = time.perf_counter() - start
    write(out / "report.json", report)
    result: dict[str, Any] = dict(
        **case,
        status="VERIFIED"
        if replay_matches and report["paths_match"] and report["outputs_match"]
        else "FAILED",
        replay_matches=replay_matches,
        construction_seconds=construction_seconds,
        generation_seconds=generation_seconds,
        evaluation_report_seconds=evaluation_report_seconds,
        archive_seconds=archive_seconds,
        fitting_seconds=None,
        fitting_status="NOT_APPLICABLE",
        trees=report["trees"],
        pairs=report["pairs"],
        class_counts=report["class_counts"],
    )
    for tree in result["trees"]:
        del tree["boundary_probes"]
    write(out / "result.json", result)
    write(
        out / "hashes.json",
        {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()},
    )
    return result


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=False)
    manifest: list[dict[str, Any]] = [
        dict(id=i, depth=depth, terminal=terminal, task=task, seed=seed)
        for i, (depth, terminal, task, seed) in enumerate(
            (d, t, k, s)
            for d in (0, 1, 3)
            for t in (0.0, 0.7)
            for k in ("regression", "classification")
            for s in range(4)
        )
    ]
    write(out / "manifest.json", manifest)
    results: list[dict[str, Any]] = [dict(**case, status="PENDING") for case in manifest]
    write(out / "progress.json", results)
    for i, case in enumerate(manifest):
        try:
            results[i] = run(case, out / str(i))
        except Exception as error:
            results[i] = dict(**case, status="FAILED", error=f"{type(error).__name__}: {error}")
        write(out / "progress.json", results)
    strata: list[dict[str, Any]] = []
    for depth in (0, 1, 3):
        for terminal in (0.0, 0.7):
            for task in ("regression", "classification"):
                selected = [
                    r
                    for r in results
                    if (r["depth"], r["terminal"], r["task"]) == (depth, terminal, task)
                ]
                trees = [t for r in selected if r["status"] == "VERIFIED" for t in r["trees"]]
                strata.append(
                    dict(
                        depth=depth,
                        terminal=terminal,
                        task=task,
                        requested=len(selected),
                        verified=sum(r["status"] == "VERIFIED" for r in selected),
                        realized_depth_counts={
                            str(d): sum(t["realized_depth"] == d for t in trees)
                            for d in range(depth + 1)
                        },
                        leaf_counts=[t["leaf_count"] for t in trees],
                        empty_leaves=sum(t["empty_leaves"] for t in trees),
                        boundary_requested=sum(t["boundary_requested"] for t in trees),
                        boundary_eligible=sum(t["boundary_eligible"] for t in trees),
                        boundary_crossed=sum(t["boundary_crossed"] for t in trees),
                    )
                )
    summary: dict[str, Any] = dict(
        requested=len(manifest),
        verified=sum(r["status"] == "VERIFIED" for r in results),
        failed=sum(r["status"] == "FAILED" for r in results),
        pending=sum(r["status"] == "PENDING" for r in results),
        strata=strata,
        source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        driver_hashes={
            f.name: fingerprint(f.read_text()) for f in Path(__file__).parent.glob("*.py")
        },
        environment=dict(
            python=platform.python_version(),
            numpy=importlib.metadata.version("numpy"),
            torch=importlib.metadata.version("torch"),
        ),
        rows=128,
        observed_law="two independent standard Gaussian coordinates",
        sampled_source="r0-extension-v1",
        function_signature="finite 128-row probe equality, not mathematical function equivalence",
    )
    write(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("requested", "verified", "failed", "pending")}))
    return int(summary["failed"] > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    raise SystemExit(main(parser.parse_args().out))
