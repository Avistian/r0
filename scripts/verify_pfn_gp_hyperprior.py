"""Finite PFN GP witness with scalar covariance reconstruction and all requested IDs."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--prior", choices=("gamma-matern52", "fixed-rbf"), default="gamma-matern52"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    recipe = p.PFNGPHyperpriorRecipe(
        p.LinearRecipe(rows=16, features=2, signal_features=2, active_features=2, context_rows=8),
        p.InputDistribution(distribution="uniform"),
        prior=args.prior,
    )
    request = g.RunRequest(
        recipe, seed=5200100, count=12, group_size=4, max_seconds=120, max_bytes=32_000_000
    )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "request": asdict(request),
                "ids": list(range(12)),
                "policy": "all outcomes; no retries or selection",
            },
            indent=2,
        )
    )
    result = g.run_generation(request, out / "archive")
    records = []
    with g.OnlineDatasetStream(request) as stream:
        for path in sorted((out / "archive").rglob("data-*.zip")):
            for task in g.load_group(path):
                online = next(stream)
                truth = json.loads(task.mechanism_json)
                h = truth["hyperparameters"]
                x = task.inputs.tolist()
                maximum = 0.0
                for i, left in enumerate(x):
                    for j, right in enumerate(x):
                        radius = (
                            math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))
                            / h["length_scale"]
                        )
                        q = math.sqrt(5) * radius
                        scalar = h["output_variance"] * (
                            (1 + q + q * q / 3) * math.exp(-q)
                            if args.prior == "gamma-matern52"
                            else math.exp(-0.5 * radius * radius)
                        )
                        maximum = max(maximum, abs(scalar - truth["covariance"][i][j]))
                raw = json.loads(task.recipe_json)
                replay = p.generate_task(
                    p.recipe_from_dict(raw["recipe"]), seed=raw["seed"], task_id=raw["task_id"]
                )
                records.append(
                    {
                        "task_id": raw["task_id"],
                        "inputs": x,
                        "scores": task.scores.tolist(),
                        "targets": task.targets.tolist(),
                        "mechanism": truth,
                        "scalar_covariance_max_error": maximum,
                        "decoded_replay_equal": torch.equal(task.targets, replay.targets),
                        "online_equal": task.recipe_json == online.task.recipe_json
                        and torch.equal(task.targets, online.task.targets),
                    }
                )
                stream.acknowledge(online.task_id, used_for_training=False)
    resume = g.run_generation(request, out / "archive")
    report = {
        "requested": 12,
        "completed": result.completed,
        "failed": result.failed,
        "pending": 12 - result.completed - result.failed,
        "resume_attempted": resume.attempted,
        "variance_underflow": sum(
            (r["mechanism"]["noise_augmentation"] or {}).get("variance_underflow", False)
            for r in records
        ),
        "std_underflow": sum(
            (r["mechanism"]["noise_augmentation"] or {}).get("std_underflow", False)
            for r in records
        ),
        "max_covariance_error": max(
            (r["scalar_covariance_max_error"] for r in records), default=None
        ),
        "records": records,
        "training": "NOT_RUN",
        "source_scope": "Appendix E GP laws only; caller-explicit uniform inputs",
        "prior": args.prior,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    assert result.completed == 12
    assert result.failed == 0
    assert resume.attempted == 0
    assert all(
        r["online_equal"] and r["decoded_replay_equal"] and r["scalar_covariance_max_error"] < 1e-10
        for r in records
    )


if __name__ == "__main__":
    main()
