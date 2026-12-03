"""Finite extension portfolio with independent arithmetic and complete draw accounting."""

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from controls import controls
from oracle import compare, inspect

from r0.modules import generation as g
from r0.modules import priors as p

FAMILIES = (
    "hard",
    "soft",
    "categorical",
    "mixed",
    "hard-pruned",
    "soft-pruned",
    "categorical-pruned",
    "mixed-pruned",
)


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def request(case: dict[str, Any]) -> p.TreeExtensionRequest:
    root = (
        p.SourceRootBase(
            p.SourceRootLaw(
                (
                    p.SourceRootCoordinate("gaussian"),
                    p.SourceRootCoordinate("categorical", probabilities=(0.1, 0.2, 0.3, 0.4)),
                )
            )
        )
        if case["family"].startswith(("categorical", "mixed"))
        else None
    )
    task = p.LinearRecipe(
        rows=64,
        context_rows=48,
        features=2,
        signal_features=2,
        active_features=2,
        task_type=case["task"],
        classes={"regression": 0, "binary": 2, "multiclass": 3}[case["task"]],
    )
    return p.TreeExtensionRequest(
        task,
        families=(case["family"],),
        leaf_families=(case["leaf"],),
        min_depth=case["depth"],
        max_depth=case["depth"],
        root=root,
    )


def run(case: dict[str, Any], out: Path) -> dict[str, Any]:
    out.mkdir()
    start = time.perf_counter()
    fitting = None
    if case["family"] == "oblivious":
        from oblivious import construct

        recipe, receipt, fitting = construct(case)
    else:
        sampled = p.sample_tree_extension(request(case), rng=np.random.default_rng(case["seed"]))
        recipe, receipt = sampled.recipe, asdict(sampled)
    construction = time.perf_counter() - start - (fitting or 0)
    record = asdict(recipe)
    write(out / "construction.json", receipt)
    start = time.perf_counter()
    task = p.generate_task(recipe, seed=7100001, task_id=case["id"])
    generation = time.perf_counter() - start
    start = time.perf_counter()
    expected, metrics = inspect(record, task.inputs.numpy())
    error = float(np.max(np.abs(expected - task.scores.numpy())))
    if not np.allclose(expected, task.scores.numpy(), atol=1e-12, rtol=1e-12):
        raise AssertionError(f"independent scores differ: {error}")
    probes = np.array([[-2, 0], [-0.25, 1], [0, 2], [0.25, 3], [2, 0]], dtype=float)
    responses, _ = inspect(record, probes)
    evaluation = time.perf_counter() - start
    start = time.perf_counter()
    archive = out / "task.zip"
    g.save_group(archive, [(case["id"], task)], max_bytes=8 * 1024**2)
    save = time.perf_counter() - start
    start = time.perf_counter()
    loaded = next(g.load_group(archive))
    load = time.perf_counter() - start
    start = time.perf_counter()
    rebuilt = p.generate_task(
        p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"]),
        seed=7100001,
        task_id=case["id"],
    )
    if (
        loaded.recipe_json != task.recipe_json
        or not torch.equal(rebuilt.targets, task.targets)
        or not torch.equal(rebuilt.inputs, task.inputs)
    ):
        raise AssertionError("saved replay mismatch")
    replay = time.perf_counter() - start
    write(
        out / "rows.json",
        {
            "inputs": task.inputs.tolist(),
            "scores": task.scores.tolist(),
            "targets": task.targets.tolist(),
            "independent_scores": expected.tolist(),
            **metrics,
        },
    )
    scalar = {k: v for k, v in metrics.items() if k != "paths_or_masses"}
    return {
        **case,
        "status": "VERIFIED",
        **scalar,
        "score_max_error": error,
        "class_counts": np.bincount(task.targets.numpy(), minlength=len(task.classes)).tolist()
        if case["task"] != "regression"
        else None,
        "mechanism_signature": digest(record),
        "five_probe_signature": digest(responses.tolist()),
        "five_probe_scores": responses.tolist(),
        "phase_seconds": {
            "construction": construction,
            "fitting": fitting,
            "generation": generation,
            "independent_evaluation": evaluation,
            "save": save,
            "load": load,
            "replay": replay,
        },
        "fitting_status": "MEASURED" if fitting is not None else "NOT_APPLICABLE",
        "archive_bytes": archive.stat().st_size,
    }


def main(out: Path, pilot: bool, oblivious: bool) -> None:
    out.mkdir(parents=True, exist_ok=False)
    grid = itertools.product(
        FAMILIES,
        (0, 3),
        ("constant", "linear", "tanh", "sin"),
        ("regression", "binary", "multiclass"),
        (7100100, 7100101),
    )
    cases = [
        {"id": i, "family": f, "depth": d, "leaf": leaf, "task": t, "seed": s}
        for i, (f, d, leaf, t, s) in enumerate(grid)
    ]
    if pilot:
        cases = [
            c
            for c in cases
            if c["leaf"] == "linear" and c["task"] == "regression" and c["seed"] == 7100100
        ]
    if oblivious:
        cases = [
            {
                "id": 400 + i,
                "family": "oblivious",
                "depth": "sampled-source-law",
                "leaf": "Gaussian-vector",
                "task": task,
                "seed": seed,
                "schema": schema,
            }
            for i, (task, seed, schema) in enumerate(
                itertools.product(
                    ("regression", "binary", "multiclass"),
                    (7200000, 7200001, 7200002),
                    ("Gaussian", "constant-nuisance"),
                )
            )
        ]
    identity = {
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runtime": str(Path(p.__file__).resolve()),
        "python": platform.python_version(),
        "driver_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
    }
    write(
        out / "manifest.json",
        {
            **identity,
            "scope": "finite authored extension portfolio; not source priors",
            "cases": cases,
            "rows": 64,
            "context_rows": 48,
            "retries": 0,
            "pilot": pilot,
        },
    )
    write(out / "oracle-controls.json", controls())
    results = [{**c, "status": "PENDING"} for c in cases]
    write(out / "results.json", results)
    for i, case in enumerate(cases):
        start = time.perf_counter()
        try:
            results[i] = run(case, out / f"case-{case['id']:04d}")
        except Exception as error:
            results[i] = {
                **case,
                "status": "FAILED",
                "error": f"{type(error).__name__}: {error}",
                "failed_attempt_seconds": time.perf_counter() - start,
            }
        write(out / "results.json", results)
    pairs = []
    for a, b in itertools.combinations(results, 2):
        if a["status"] == b["status"] == "VERIFIED" and all(
            a[k] == b[k] for k in ("family", "depth", "leaf", "task")
        ):
            pairs.append(
                {
                    "ids": [a["id"], b["id"]],
                    "semantics": (
                        "matched five input rows; class decisions are argmax/threshold "
                        "of scores, not sampled labels"
                    ),
                    **compare(
                        np.array(a["five_probe_scores"]),
                        np.array(b["five_probe_scores"]),
                        a["task"],
                    ),
                }
            )
    write(out / "pairs.json", pairs)
    summary = {
        **identity,
        "requested": len(cases),
        "terminal_counts": {
            s: sum(r["status"] == s for r in results) for s in ("VERIFIED", "FAILED", "PENDING")
        },
        "pairs": len(pairs),
        "timing_qualification": (
            "bounded local diagnostic; may be contended, not production throughput"
        ),
        "downstream_benefit": "NOT_MEASURED",
    }
    write(out / "summary.json", summary)
    print(json.dumps(summary))
    if summary["terminal_counts"]["FAILED"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--oblivious", action="store_true")
    args = parser.parse_args()
    main(args.out, args.pilot, args.oblivious)
