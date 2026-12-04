"""Controlled dimension/length-scale GP study; no generator defaults or filters change."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from geometry import inspect

from r0.modules import generation as g
from r0.modules import priors as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offline_task_readiness"))
from probe import measure, score_regression  # noqa: E402


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def curve_subset(task, entry):
    # Optional public API from PR168; this is a separate repeated-fold protocol.
    if entry["dimension"] != 32 or entry["noise_ratio"] != 0 or entry["seed_index"] >= 2:
        return None
    if not hasattr(g, "probe_learning_curve"):
        raise ValueError("--learning-curves requires the public learning-curve API from PR168")
    protocol = g.LearningCurveProtocol(train_sizes=(32, 128), validation_rows=64, repeats=3)
    return g.probe_learning_curve(task, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--learning-curves", action="store_true")
    args = parser.parse_args()
    if args.learning_curves and not hasattr(g, "probe_learning_curve"):
        parser.error("--learning-curves requires the public API from PR168")
    args.out.mkdir(parents=True, exist_ok=False)
    entries = [
        {
            "id": f"d{d}-l{length}-n{noise}-s{seed}",
            "dimension": d,
            "length_scale": float(length),
            "noise_ratio": noise,
            "seed_index": seed,
            "seed": 310000 + seed,
        }
        for seed in range(8)
        for d in (2, 8, 32)
        for length in (1, 2, 4, 8)
        for noise in (0.0, 0.5)
    ]
    binding = {
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "driver_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.glob("*.py")
        },
        "baseline_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "offline_task_readiness/probe.py").read_bytes()
        ).hexdigest(),
    }
    write(
        args.out / "request.json",
        {
            "protocol": "gp-lengthscale-readiness-v1",
            "cases": entries,
            "binding": binding,
            "learning_curve_subset_requested": args.learning_curves,
        },
    )
    states = {e["id"]: "PENDING" for e in entries}
    write(args.out / "progress.json", states)
    results = []
    reference = {}
    input_prefixes = {}
    noise_reference = {}
    for entry in entries:
        out = args.out / entry["id"]
        out.mkdir()
        try:
            d, length, seed = entry["dimension"], entry["length_scale"], entry["seed"]
            recipe = p.GaussianProcessRecipe(
                task=p.LinearRecipe(
                    rows=256,
                    context_rows=192,
                    features=d,
                    signal_features=d,
                    active_features=d,
                    noise_ratio=entry["noise_ratio"],
                ),
                inputs=p.InputDistribution(
                    distribution="gaussian", location=0.0, scale=1.0, bound=None
                ),
                kernels=(p.StationaryKernel(length_scale=length),),
                calibration_rows=32,
            )
            task = p.generate_task(recipe, seed=seed, task_id=29)
            key = (seed, d)
            if key not in reference:
                reference[key] = (
                    task.inputs.clone(),
                    task.context_indices.clone(),
                    task.query_indices.clone(),
                )
            matched = all(
                torch.equal(a, b)
                for a, b in zip(
                    reference[key],
                    (task.inputs, task.context_indices, task.query_indices),
                    strict=True,
                )
            )
            if not matched:
                raise AssertionError("length scale/noise changed matched input rows or splits")
            if seed not in input_prefixes:
                input_prefixes[seed] = task.inputs.clone()
            prefix = input_prefixes[seed]
            common = min(prefix.shape[1], task.inputs.shape[1])
            if not torch.equal(prefix[:, :common], task.inputs[:, :common]):
                raise AssertionError("dimension change did not preserve common feature streams")
            if task.inputs.shape[1] > prefix.shape[1]:
                input_prefixes[seed] = task.inputs.clone()
            noise_key = (seed, d, length)
            if noise_key not in noise_reference:
                noise_reference[noise_key] = task.scores.clone()
            if not torch.equal(noise_reference[noise_key], task.scores):
                raise AssertionError("observation noise changed the noiseless GP scores")
            geometry, arrays = inspect(task, length)
            if entry["noise_ratio"] == 0:
                np.savez_compressed(out / "kernel-oracle.npz", **arrays)
            geometry["kernel_array_case"] = entry["id"].replace("n0.5", "n0.0")
            write(out / "geometry.json", geometry)
            report = measure(task, train_rows=128, holdout_rows=64, seed=0)
            target = task.targets[report["holdout_rows"]].numpy()
            mean = float(task.targets[report["fit_rows"]].numpy().mean())
            prediction = np.full(len(target), mean)
            report["models"]["constant"] = {
                "status": "available",
                "predictions": prediction.tolist(),
                "fit_mean": mean,
                **score_regression(target, prediction),
            }
            write(out / "context-report.json", report)
            g.save_group(out / "task.zip", [(29, task)], max_bytes=8 * 1024**2)
            reopened = next(g.load_group(out / "task.zip"))
            replay = p.generate_task(
                p.recipe_from_dict(json.loads(reopened.recipe_json)["recipe"]),
                seed=seed,
                task_id=29,
            )
            if not torch.equal(task.inputs, replay.inputs) or not torch.equal(
                task.targets, replay.targets
            ):
                raise AssertionError("saved recipe replay differs")
            if args.learning_curves:
                curve = curve_subset(task, entry)
                if curve is not None:
                    write(out / "learning-curve.json", curve)
            result = {
                **entry,
                "status": "REPORTED",
                "matched_inputs_splits": True,
                "archive_replay": True,
                "matched_feature_prefixes": True,
                "matched_noiseless_noise_pair": True,
                **{
                    name + "_state": report["models"][name]["status"]
                    for name in ("constant", "linear", "lightgbm")
                },
                "expected_cross_row": geometry["expected_independent_cross_row"],
                "empirical_cross_row": geometry["empirical_off_diagonal_mean"],
                "participation_ratio": geometry["participation_ratio"],
                "centered_participation_ratio": geometry["centered_participation_ratio"],
                "native_kernel_max_error": geometry["native_kernel_max_error"],
                **{
                    name + "_r2": report["models"][name].get("r2")
                    for name in ("constant", "linear", "lightgbm")
                },
            }
        except Exception as error:
            result = {**entry, "status": "FAILED", "error": f"{type(error).__name__}: {error}"}
        write(out / "result.json", result)
        results.append(result)
        states[entry["id"]] = result["status"]
        write(args.out / "progress.json", states)
        print(json.dumps(result), flush=True)
    fields = sorted(set().union(*(row.keys() for row in results)))
    with (args.out / "matrix.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "requested": len(entries),
        "reported": sum(r["status"] == "REPORTED" for r in results),
        "failed": sum(r["status"] == "FAILED" for r in results),
        "pending": 0,
        "binding": binding,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "torch", "scikit-learn", "lightgbm")
        },
        "model_metric_counts": {
            name: {
                "model_available": sum(r.get(name + "_state") == "available" for r in results),
                "metric_defined": sum(r.get(name + "_r2") is not None for r in results),
                "metric_undefined": sum(r.get(name + "_r2") is None for r in results),
            }
            for name in ("constant", "linear", "lightgbm")
        },
        "training_consumed": 0,
        "selection_applied": False,
        "generator_defaults_changed": False,
        "source_equivalence": "NOT_VERIFIED",
        "downstream_benefit": "NOT_MEASURED",
        "timing_context": "Local CPU diagnostic; throughput NOT_MEASURED",
    }
    write(args.out / "summary.json", summary)
    write(
        args.out / "hashes.json",
        {
            str(path.relative_to(args.out)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in args.out.rglob("*")
            if path.is_file()
        },
    )
    print(json.dumps(summary))
    return int(summary["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
