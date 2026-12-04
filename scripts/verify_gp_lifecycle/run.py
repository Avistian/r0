"""Bounded direct GP lifecycle generation, independent equations and delivery receipts."""

import argparse
import hashlib
import json
import math
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cases import cases
from oracle import gp_draw

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[2]


def same(a: p.TrainingTask, b: p.TrainingTask) -> None:
    for key in ("inputs", "targets", "scores", "probabilities", "context_indices", "query_indices"):
        left, right = getattr(a, key), getattr(b, key)
        if left is None or right is None:
            assert left is right
        else:
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert json.loads(a.recipe_json) == json.loads(b.recipe_json)
    assert json.loads(a.mechanism_json) == json.loads(b.mechanism_json)
    assert a.feature_schema == b.feature_schema
    assert a.classes == b.classes


def check(recipe: p.Recipe, seed: int, task_id: int, expected: Any, draws: Any, out: Path):
    start = time.perf_counter()
    generated = p.generate_task(recipe, seed=seed, task_id=task_id)
    np.testing.assert_allclose(generated.scores[:, 0], expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(generated.targets, expected, atol=1e-10, rtol=1e-10)
    draw_reports = [gp_draw(draw) for draw in draws]
    assert all(report["passed"] for report in draw_reports)
    error = float(np.max(np.abs(generated.targets.numpy() - expected)))
    decoded = p.recipe_from_dict(json.loads(generated.recipe_json)["recipe"])
    same(generated, p.generate_task(decoded, seed=seed, task_id=task_id))
    wrong_identity = False
    try:
        p.generate_task(recipe, seed=seed + 1, task_id=task_id)
    except ValueError:
        wrong_identity = True
    assert wrong_identity
    request = g.RunRequest(
        recipe,
        seed=seed,
        count=1,
        start=task_id,
        group_size=1,
        max_seconds=60,
        max_bytes=32 * 1024**2,
    )
    result = g.run_generation(request, out)
    assert result.completed == 1
    assert result.failed == 0
    path = next(out.rglob("data-*.zip"))
    same(generated, next(g.load_group(path)))
    assert g.run_generation(request, out).attempted == 0
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        same(generated, item.task)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    return {
        "status": "PASS",
        "target_max_error": error,
        "gp_draw_oracles": draw_reports,
        "decode_archive_online_identity": "PASS",
        "wrong_identity_refusal": "PASS",
        "resume_no_new_tasks": "PASS",
        "elapsed_seconds_contended": time.perf_counter() - start,
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "recipe_sha256": hashlib.sha256(
            json.dumps(asdict(recipe), sort_keys=True).encode()
        ).hexdigest(),
        "actual_targets": generated.targets.tolist(),
        "expected_targets": expected.tolist(),
        "difficulty": "NOT_MEASURED",
        "source_rng_distribution": "NOT_VERIFIED",
        "trained": 0,
    }


def negative_probes() -> dict[str, bool]:
    results = {}
    for name, locations, kernel in (
        ("singular", ((0.0,), (0.0,)), p.GPColumnKernel()),
        ("nonfinite_covariance", ((0.0,), (1.0,)), p.GPColumnKernel(amplitude=1e200)),
    ):
        try:
            p.build_gp_columns(locations, ((1.0,), (2.0,)), kernels=(kernel,))
        except ValueError:
            results[name] = True
        else:
            results[name] = False
    literal = p.build_gp_columns(
        ((0.0,), (math.sqrt(2 * math.log(2)),)),
        ((2.0,), (0.0,)),
        kernels=(p.GPColumnKernel(length_scale=1.0),),
    )
    results["two_row_analytic_values"] = literal.values == ((2.0,), (1.0,))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=86)
    args = parser.parse_args()
    if not 1 <= args.limit <= 86:
        raise ValueError("explicit case limit must be1..86")
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (name, recipe, seed, task_id, expected, draws) in enumerate(cases()):
        if index >= args.limit:
            break
        key = f"{name}-{seed}"
        report = {
            "case": key,
            "recipe_type": type(recipe).__name__,
            "seed": seed,
            "task_id": task_id,
        }
        try:
            report.update(
                check(recipe, seed, task_id, expected, draws, args.out / "archives" / key)
            )
        except Exception as error:
            report.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        (args.out / f"{key}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        results.append(report)
        print(key, report["status"], flush=True)
        if report["status"] == "FAIL":
            break
    probes = negative_probes()
    summary = {
        "production_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "verifier_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "planned_cases": args.limit,
        "executed": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "recipe_types": sorted({r["recipe_type"] for r in results}),
        "negative_and_literal_probes": probes,
        "scope": "finite regression GP equations and lifecycles; not every generator",
        "timing_qualification": "contended CPU run; not a throughput qualification",
        "source_distribution_equivalence": "NOT_VERIFIED",
        "difficulty": "NOT_MEASURED",
        "training_updates": 0,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["passed"] != args.limit or not all(probes.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
