"""Fresh analytic controls for the predeclared context-learning-curve screen."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def control(task_type: TaskType, kind: str, seed: int) -> p.TrainingTask:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(256, 3))
    classes = {"regression": 0, "binary": 2, "multiclass": 3}[task_type]
    if kind == "noise":
        y = rng.normal(size=256) if not classes else rng.integers(classes, size=256)
    elif task_type == "regression":
        y = x[:, 0] if kind == "easy" else x[:, 0] ** 2
    elif task_type == "binary":
        y = (
            (x[:, 0] > 0).astype(np.int64)
            if kind == "easy"
            else ((x[:, 0] > 0) != (x[:, 1] > 0)).astype(np.int64)
        )
    else:
        y = np.argmax(x, axis=1) if kind == "easy" else np.digitize(np.abs(x[:, 0]), [0.43, 0.97])
    base = p.generate_task(
        p.LinearRecipe(
            rows=256,
            context_rows=192,
            features=3,
            signal_features=3,
            active_features=3,
            task_type=task_type,
            classes=classes,
        ),
        seed=seed,
        task_id=0,
    )
    identity = f"analytic-control-v1:{task_type}:{kind}:{seed}"
    return replace(
        base,
        inputs=torch.tensor(x),
        targets=torch.tensor(y),
        probabilities=None,
        source_task_id=identity,
        episode_id=identity,
        recipe_json=json.dumps(
            {"version": "analytic-control-v1", "task_type": task_type, "kind": kind, "seed": seed}
        ),
        mechanism_json=json.dumps({"family": "analytic_control", "kind": kind}),
    )


def interval(values: list[float]) -> dict[str, Any]:
    rng = np.random.default_rng(2800099)
    data = np.asarray(values)
    means = data[rng.integers(len(data), size=(2000, len(data)))].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "tasks": len(data),
        "mean": float(data.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "task_values": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks-per-cell", type=int, default=12)
    parser.add_argument("--seed-base", type=int, default=2810000)
    args = parser.parse_args()
    if not 12 <= args.tasks_per_cell <= 100 or not 0 <= args.seed_base < 2**31:
        raise ValueError("controls require a declared bounded count and seed namespace")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    protocol = g.LearningCurveProtocol(
        train_sizes=(8, 32, 128), validation_rows=64, repeats=3, seed=2800099
    )
    types: tuple[TaskType, ...] = ("regression", "binary", "multiclass")
    proposals: list[dict[str, Any]] = [
        {"task_type": t, "kind": kind, "seed": args.seed_base + 10000 * ti + 100 * ki + i}
        for ti, t in enumerate(types)
        for ki, kind in enumerate(("easy", "nonlinear", "noise"))
        for i in range(args.tasks_per_cell)
    ]
    files = [Path(__file__), Path(g.probe_learning_curve.__code__.co_filename)]
    write(
        out / "manifest.json",
        {
            "version": "fresh-analytic-controls-v2",
            "tasks_per_cell": args.tasks_per_cell,
            "seed_base": args.seed_base,
            "tasks": proposals,
            "protocol": asdict(protocol),
            "margin": 0.02,
            "bootstrap": "2000 whole-task resamples; seed2800099; percentile95%",
            "control_equations": {
                "regression": ["x0", "x0 squared", "independent normal"],
                "binary": ["x0>0", "xor(x0>0,x1>0)", "independent uniform class"],
                "multiclass": [
                    "argmax(x0,x1,x2)",
                    "abs(x0) bins .43/.97",
                    "independent uniform class",
                ],
            },
            "files": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        },
    )
    reports: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i, proposal in enumerate(proposals):
        task = control(proposal["task_type"], proposal["kind"], proposal["seed"])
        report = g.probe_learning_curve(task, protocol)
        write(out / "raw" / f"{i:03d}.json", report)
        write(
            out / "fixtures" / f"{i:03d}.json",
            {
                "inputs": task.inputs.numpy().tolist(),
                "targets": task.targets.numpy().tolist(),
                "context_indices": task.context_indices.numpy().tolist(),
                "query_indices": task.query_indices.numpy().tolist(),
            },
        )
        reports.append((proposal, report))
        if (i + 1) % 12 == 0:
            print(f"Completed {i + 1}/{len(proposals)} controls", flush=True)
    cells: list[dict[str, Any]] = []
    for task_type in types:
        for kind in ("easy", "nonlinear", "noise"):
            selected = [r for p, r in reports if p["task_type"] == task_type and p["kind"] == kind]
            metrics: dict[str, Any] = {}
            valid = all(r["status"] == "available" for r in selected)
            if valid:
                for learner in ("linear", "forest"):
                    metrics[learner + "_gain_over_constant"] = interval(
                        [
                            r["summary"]["128"]["constant"]["mean_loss"]
                            - r["summary"]["128"][learner]["mean_loss"]
                            for r in selected
                        ]
                    )
                    metrics[learner + "_context_gain"] = interval(
                        [
                            r["summary"]["8"][learner]["mean_loss"]
                            - r["summary"]["128"][learner]["mean_loss"]
                            for r in selected
                        ]
                    )
                metrics["forest_over_linear"] = interval(
                    [
                        r["summary"]["128"]["linear"]["mean_loss"]
                        - r["summary"]["128"]["forest"]["mean_loss"]
                        for r in selected
                    ]
                )
            passed = valid and (
                metrics["linear_gain_over_constant"]["lower"] > 0.02
                if kind == "easy"
                else metrics["forest_over_linear"]["lower"] > 0.02
                if kind == "nonlinear"
                else all(
                    metrics[m + "_gain_over_constant"]["upper"] <= 0.02
                    for m in ("linear", "forest")
                )
            )
            cells.append(
                {
                    "task_type": task_type,
                    "kind": kind,
                    "requested": args.tasks_per_cell,
                    "available": sum(r["status"] == "available" for r in selected),
                    "status": "PASS" if passed else "INVALID",
                    "metrics": metrics,
                }
            )
    write(
        out / "summary.json",
        {
            "status": "PASS" if all(c["status"] == "PASS" for c in cells) else "INVALID",
            "cells": cells,
            "tasks": len(reports),
            "learner_fits": sum(len(r["folds"]) * 2 for _, r in reports),
            "tfm_updates": 0,
            "downstream_benefit": "NOT_MEASURED",
            "candidate_screen": "NOT_RUN",
        },
    )


if __name__ == "__main__":
    main()
