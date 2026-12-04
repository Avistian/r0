"""Bounded row-owned population mathematics and direct saved/online lifecycle delivery."""

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cases import cases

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
    for key in ("recipe_json", "mechanism_json"):
        assert json.loads(getattr(a, key)) == json.loads(getattr(b, key))
    for key in (
        "source_task_id",
        "episode_id",
        "task_type",
        "target_origin",
        "feature_schema",
        "classes",
    ):
        assert getattr(a, key) == getattr(b, key)


def check(recipe: p.Recipe, seed: int, task_id: int, expected: Any, forced: Any, out: Path):
    start = time.perf_counter()
    generated = p.generate_task(recipe, seed=seed, task_id=task_id)
    np.testing.assert_allclose(generated.targets, expected, atol=1e-12, rtol=1e-12)
    if generated.task_type == "regression":
        np.testing.assert_allclose(generated.scores[:, 0], expected, atol=1e-12, rtol=1e-12)
    if isinstance(recipe, (p.RecursivePopulationRecipe, p.RecursivePopulationIntervention)):
        inputs = generated.inputs.numpy()
        np.testing.assert_allclose(
            recipe.parent_rows,
            np.column_stack((inputs[:, 0] + 2 * inputs[:, 1], inputs[:, 1])),
            atol=1e-12,
            rtol=0,
        )
    else:
        raw = (
            recipe.original
            if isinstance(
                recipe,
                (
                    p.CalibratedPopulationGraph,
                    p.CalibratedPopulationQuery,
                    p.CalibratedPopulationIntervention,
                ),
            )
            else recipe
        )
        if isinstance(raw, p.RecursivePopulationGraph):
            parents = raw.bindings[0].inputs
        else:
            assert isinstance(raw, p.RecursivePopulationGraphIntervention)
            parents = dict(raw.inputs)[1]
        np.testing.assert_array_equal(parents, generated.inputs.numpy())
    if forced is not None:
        np.testing.assert_array_equal(generated.inputs[:, 0], forced)
    wrong_identity = False
    try:
        p.generate_task(recipe, seed=seed + 1, task_id=task_id)
    except ValueError:
        wrong_identity = True
    assert wrong_identity
    limits = getattr(recipe, "limits", None)
    assert isinstance(limits, p.CausalLimits)
    reopened = p.recipe_from_dict(json.loads(generated.recipe_json)["recipe"], limits=limits)
    same(generated, p.generate_task(reopened, seed=seed, task_id=task_id))
    request = g.RunRequest(
        recipe,
        seed=seed,
        count=1,
        start=task_id,
        group_size=1,
        max_seconds=120,
        max_bytes=64 * 1024**2,
        causal_limits=limits,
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
        "task_type": generated.task_type,
        "target_max_error": float(np.max(np.abs(generated.targets.numpy() - expected))),
        "parent_input_equations": "PASS",
        "frozen_leaf_target_equations": "PASS",
        "archive_decode_online_identity": "PASS",
        "resume_no_new_tasks": "PASS",
        "wrong_identity_refusal": "PASS",
        "elapsed_seconds_contended": time.perf_counter() - start,
        "actual_targets": generated.targets.tolist(),
        "expected_targets": expected.tolist(),
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "recipe_sha256": hashlib.sha256(
            json.dumps(asdict(recipe), sort_keys=True).encode()
        ).hexdigest(),
        "source_sampling_law": "NOT_VERIFIED",
        "difficulty": "NOT_MEASURED",
        "trained": 0,
    }


def negative_probes() -> dict[str, bool]:
    probes = {}
    for name, construct in (
        (
            "nonfinite_leaf",
            lambda: p.RecursiveTreeNode(0, 0.0, (-1.0, 1.0), 0, value=(float("inf"),)),
        ),
        ("inverted_depth", lambda: p.RecursiveForestPlan(min_depth=2, max_depth=1)),
    ):
        try:
            construct()
        except ValueError:
            probes[name] = True
        else:
            probes[name] = False
    return probes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=90)
    args = parser.parse_args()
    if not 1 <= args.limit <= 90:
        raise ValueError("explicit case limit must be1..90")
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (name, recipe, seed, task_id, expected, forced) in enumerate(cases()):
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
                check(recipe, seed, task_id, expected, forced, args.out / "archives" / key)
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
        "negative_probes": probes,
        "planned_cases": args.limit,
        "executed": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "recipe_types": sorted({r["recipe_type"] for r in results}),
        "scope": "finite conditional row-owned forest and calibrated lifecycle proof",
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
