"""Exercise bounded public generation paths; report each proof dimension separately."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from cases import cases, public_recipe_types
from oracle import compare

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[2]


def equal(left: p.TrainingTask, right: p.TrainingTask) -> None:
    for field in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
        "missing_mask",
    ):
        a, b = getattr(left, field), getattr(right, field)
        if a is None or b is None:
            assert a is b, field
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    for field in (
        "task_type",
        "classes",
        "feature_schema",
        "target_origin",
        "source_task_id",
        "episode_id",
    ):
        assert getattr(left, field) == getattr(right, field), field
    for field in ("recipe_json", "mechanism_json"):
        assert json.loads(getattr(left, field)) == json.loads(getattr(right, field)), field


def online(run: g.RunRequest) -> p.TrainingTask:
    with g.OnlineDatasetStream(run, workers=1) as stream:
        item = next(stream)
        task = item.task
        stream.acknowledge(item.task_id, used_for_training=False)
        state = g.OnlineStreamState.from_dict(stream.state_dict())
    with g.OnlineDatasetStream(run, workers=1, state=state) as resumed:
        assert next(resumed, None) is None
    assert state.trained == 0
    return task


def refusal(observation: Any, clean: p.TrainingTask) -> bool:
    bad = clean.inputs.clone()
    bad[0, 0] = float("inf")
    try:
        observation.apply(replace(clean, inputs=bad), p.CausalLimits())
    except (ValueError, RuntimeError):
        return True
    return False


def verify(clean_request: g.RunRequest, request: g.RunRequest, folder: Path, profile: str):
    phases: dict[str, float] = {}
    start = time.perf_counter()
    clean = online(clean_request)
    phases["clean_online_generation_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    result = g.run_generation(request, folder)
    assert result.completed == 1
    assert result.failed == 0
    paths = sorted(folder.rglob("data-*.zip"))
    assert len(paths) == 1
    saved = next(g.load_group(paths[0]))
    archive_digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    assert g.run_generation(request, folder).attempted == 0
    assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == archive_digest
    phases["offline_generate_save_load_resume_seconds"] = time.perf_counter() - start
    assert request.observation is not None
    restored = request.observation.validate(saved, p.CausalLimits())
    equal(clean, restored)
    start = time.perf_counter()
    equal(saved, online(request))
    phases["observed_online_generation_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    oracle = (
        compare(profile, clean, saved)
        if profile != "configured"
        else {
            "status": "NOT_MEASURED",
            "scope": "configured observation numerical law not independently checked",
        }
    )
    if profile != "configured":
        assert oracle["passed"], oracle
    phases["independent_observation_oracle_seconds"] = time.perf_counter() - start
    assert refusal(request.observation, clean)
    query_invariance = "NOT_MEASURED"
    if profile != "configured":
        # These three authored profiles must never fit/select from query labels.
        labels = clean.targets.clone()
        labels[clean.query_indices] = 0
        changed = request.observation.apply(replace(clean, targets=labels), p.CausalLimits())
        torch.testing.assert_close(changed.inputs, saved.inputs, rtol=0, atol=0, equal_nan=True)
        query_invariance = "PASS"
    return {
        "status": "PASS",
        "emitted_source_recipe_version": json.loads(clean.recipe_json)["recipe"].get("version"),
        "task_type": saved.task_type,
        "rows": len(saved.inputs),
        "features": saved.inputs.shape[1],
        "observation_oracle": oracle,
        "archive_replay": "PASS",
        "online_identity": "PASS",
        "resume_no_new_tasks": "PASS",
        "nonfinite_refusal": "PASS",
        "query_label_invariance": query_invariance,
        "source_numerical_oracle": "NOT_RUN",
        "source_distribution_equivalence": "NOT_VERIFIED",
        "difficulty": "NOT_MEASURED",
        "trained": 0,
        "phase_groups": phases,
        "archive_sha256": archive_digest,
        "excerpt": {
            "scope": "first eight rows only; full task checked",
            "clean_inputs": clean.inputs[:8].tolist(),
            "observed_inputs": [
                [None if torch.isnan(v) else float(v) for v in row] for row in saved.inputs[:8]
            ],
            "context_indices": clean.context_indices.tolist(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    types: set[str] = set()
    for name, config, profile, clean, request in cases(ROOT):
        key = f"{name}-{profile}-{request.seed}"
        types.add(type(request.recipe).__name__)
        case: dict[str, Any] = {
            "case": key,
            "config": config,
            "profile": profile,
            "seed": request.seed,
            "request_recipe_type": type(request.recipe).__name__,
        }
        try:
            case.update(verify(clean, request, args.out / "archives" / key, profile))
        except Exception as error:
            case.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        (args.out / f"{key}.json").write_text(json.dumps(case, indent=2, allow_nan=False) + "\n")
        results.append(case)
        print(key, case["status"], flush=True)
    malformed = False
    try:
        p.MeasurementStage("affine", (0,), (("scale", float("nan")),))
    except ValueError:
        malformed = True
    summary = {
        "source_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "verifier_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "config_sha256": {
            name: hashlib.sha256((ROOT / "configs/generation" / name).read_bytes()).hexdigest()
            for name in sorted({r["config"] for r in results})
        },
        "cases": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "malformed_nonfinite_parameter_refusal": malformed,
        "request_types_exercised": sorted(types),
        "public_recipe_type_count": len(public_recipe_types()),
        "observation_request_types": sorted(
            {type(r.observation).__name__ for *_, r in cases(ROOT)}
        ),
        "direct_request_recipe_types_not_exercised": sorted(public_recipe_types() - types),
        "scope": "finite authored composition evidence; not every generator, source prior or shape",
        "registry_note": "request type coverage; emitted construction recipes recorded separately",
        "base_generator_numerical_correctness": "NOT_ESTABLISHED_BY_THIS_RUNNER",
        "difficulty": "NOT_MEASURED",
        "gpu_or_hosted": "NOT_RUN",
        "training_updates": 0,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "matrix.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case", "config", "profile", "seed", "status"))
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in results)
    if summary["passed"] != len(results) or not malformed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
