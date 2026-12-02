"""Retain finite backend/schema/resampling evidence through public fitting and archive APIs."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from cases import BACKENDS, RESAMPLING, SCHEMAS, TASKS, build, cases
from oracle import compare, fitting_disabled

from r0.modules import generation as g
from r0.modules import priors as p


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_case(case, out):
    backend, task, schema, mode = case
    identity = "--".join(case)
    directory = out / identity
    directory.mkdir()
    started = time.perf_counter()
    source, pool, plans, sampling = build(*case)
    population_seconds = time.perf_counter() - started
    started = time.perf_counter()
    graph = p.fit_shared_population_graph(source, pool, plans, resampling=sampling, seed=19)
    fit_export_seconds = time.perf_counter() - started
    write(directory / "frozen-graph.json", asdict(graph))
    started = time.perf_counter()
    comparisons = [compare(fit) for fit in graph.fits]
    oracle_seconds = time.perf_counter() - started
    write(directory / "backend-oracles.json", comparisons)
    started = time.perf_counter()
    generated = p.generate_task(graph, seed=31, task_id=29)
    generation_seconds = time.perf_counter() - started
    started = time.perf_counter()
    archive = directory / "task.zip"
    g.save_group(archive, [(29, generated)], max_bytes=8 * 1024**2)
    with fitting_disabled():
        reopened = next(g.load_group(archive))
        replay = p.generate_task(
            p.recipe_from_dict(json.loads(reopened.recipe_json)["recipe"]), seed=31, task_id=29
        )
    replay_matches = (
        torch.equal(generated.inputs, replay.inputs)
        and torch.equal(generated.targets, replay.targets)
        and reopened.recipe_json == generated.recipe_json
    )
    archive_replay_seconds = time.perf_counter() - started
    common = torch.tensor([[-2.0, 0.0], [-1.0, 1.0], [0.0, 2.0], [1.0, 0.0], [2.0, 1.0]])
    outputs = [p.evaluate_frozen_function(fit.function, common).numpy() for fit in graph.fits]
    left, right = (value.flatten() for value in outputs)
    correlation = float(np.corrcoef(left, right)[0, 1]) if left.std() and right.std() else None
    output_semantics = "regression-values"
    labels = None
    if task != "regression":
        output_semantics = "class-labels"
        labels = outputs
        if backend == "xgboost":
            output_semantics = "binary-probability" if task == "binary" else "class-probabilities"
            labels = [
                (value >= 0.5).astype(int) if task == "binary" else value.argmax(axis=1)
                for value in outputs
            ]
    write(
        directory / "joint-probes.json",
        {
            "output_semantics": output_semantics,
            "correlation_semantics": "Pearson of flattened numeric outputs; not label agreement",
            "equality_semantics": "fraction of exactly equal emitted scalar coordinates",
            "class_label_disagreement": None
            if labels is None
            else float(np.mean(labels[0] != labels[1])),
            "label_rule": "native sklearn labels; XGBoost binary >= 0.5 or multiclass argmax",
            "inputs": common.tolist(),
            "outputs": [v.tolist() for v in outputs],
            "correlation": correlation,
            "undefined_correlation": correlation is None,
            "equal_output_fraction": float(np.mean(left == right)),
            "exact_function_duplicate": graph.fits[0].function == graph.fits[1].function,
        },
    )
    index_matches = []
    for fit in graph.fits:
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [67, 0x534652, fit.node if mode == "independent-bootstrap" else 0]
            )
        )
        expected = (
            tuple(range(48)) if mode == "full" else tuple(map(int, rng.integers(48, size=48)))
        )
        index_matches.append(fit.indices == expected)
    result = {
        "case": identity,
        "backend": backend,
        "backend_task": task,
        "fit_schema": schema,
        "outer_resampling": mode,
        "status": "PASS"
        if replay_matches and all(index_matches) and all(row["passed"] for row in comparisons)
        else "FAIL",
        "fits": len(graph.fits),
        "probe_rows": sum(len(v["probes"]) for v in comparisons),
        "max_prediction_error": max(v["max_prediction_error"] for v in comparisons),
        "max_probability_error": max(v["max_probability_error"] for v in comparisons),
        "archive_replay_matches": replay_matches,
        "index_oracle_matches": all(index_matches),
        "population_seconds": population_seconds,
        "fit_export_seconds": fit_export_seconds,
        "oracle_fit_and_prediction_seconds": oracle_seconds,
        "generation_seconds": generation_seconds,
        "archive_replay_seconds": archive_replay_seconds,
        "frozen_evaluation_seconds": sum(v["frozen_evaluation_seconds"] for v in comparisons),
        "replay_backend_fitting_disabled": True,
    }
    write(directory / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for name, choices in (
        ("backend", BACKENDS),
        ("task", TASKS),
        ("schema", SCHEMAS),
        ("resampling", RESAMPLING),
    ):
        parser.add_argument(f"--{name}", choices=choices)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    selected = [
        case
        for case in cases()
        if all(
            value is None or value == part
            for value, part in zip(
                (args.backend, args.task, args.schema, args.resampling), case, strict=True
            )
        )
    ]
    results = []
    for case in selected:
        try:
            result = run_case(case, args.out)
        except Exception as error:
            result = {
                "case": "--".join(case),
                "status": "FAIL",
                "error": f"{type(error).__name__}: {error}",
            }
            write(args.out / "--".join(case) / "failure.json", result)
        results.append(result)
        print(json.dumps(result), flush=True)
    fields = sorted(set().union(*(row.keys() for row in results)))
    with (args.out / "matrix.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "protocol": "r0-tree-compatibility-v1",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "verifier_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "torch", "scikit-learn", "xgboost-cpu")
        },
        "proposed": len(selected),
        "passed": sum(r["status"] == "PASS" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
        "queued": 0,
        "consumed": 0,
        "source_profile_equivalence": "NOT_VERIFIED",
        "gpu": "NOT_MEASURED",
        "downstream_benefit": "NOT_MEASURED",
    }
    write(args.out / "summary.json", summary)
    hashes = {
        str(path.relative_to(args.out)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.out.rglob("*"))
        if path.is_file()
    }
    write(args.out / "hashes.json", hashes)
    print(json.dumps(summary))
    return int(summary["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
