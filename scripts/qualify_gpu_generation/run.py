"""User-run CPU/CUDA agreement, archive replay and resume; never installs or launches cloud."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from cases import cases

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[2]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def comparisons(cpu, device, *, exact):
    records = {}
    for field in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
    ):
        a, b = getattr(cpu, field), getattr(device, field)
        if a is None or b is None:
            assert a is b, field
            records[field] = None
            continue
        a, b = a.cpu(), b.cpu()
        if a.is_floating_point():
            maximum = float((a - b).abs().max())
            torch.testing.assert_close(a, b, rtol=0 if exact else 1e-10, atol=0 if exact else 1e-10)
        else:
            maximum = int((a - b).abs().max())
            assert torch.equal(a, b), field
        records[field] = {
            "maximum_absolute_error": maximum,
            "dtype": str(a.dtype),
            "shape": list(a.shape),
        }
    assert cpu.classes == device.classes
    assert cpu.feature_schema == device.feature_schema
    return records


def refusals(root):
    result = []
    direct = g.load_request(root / "configs/generation/direct-forest-cpu.json")
    observation = g.OrderedObservationRequest.from_sequence(
        p.ObservationSequence(
            (p.MeasurementObservationStage((p.MeasurementStage("affine", (0,)),)),)
        )
    )
    basic = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8),
        seed=31,
        count=1,
        max_seconds=120,
        max_bytes=8_000_000,
        device="cuda",
    )
    checks = (
        (
            "direct-forest",
            lambda: p.generate_task(direct.recipe, seed=31, task_id=0, device="cuda"),
        ),
        ("ordered-observations", lambda: replace(basic, observation=observation)),
        ("online-stream", lambda: g.OnlineDatasetStream(basic)),
    )
    for name, call in checks:
        try:
            call()
        except ValueError as error:
            result.append({"route": name, "status": "REFUSED", "reason": str(error)})
        else:
            raise AssertionError(f"CPU-only route unexpectedly accepted CUDA: {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    environment = {
        "source_head": (
            os.environ.get("R0_QUALIFICATION_SOURCE")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        ),
        "driver_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "requested_device": args.device,
        "cpu_threads": torch.get_num_threads(),
        "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    write(args.out / "environment.json", environment)
    write(args.out / "cpu-only-refusals.json", refusals(ROOT))
    if args.device == "cuda" and not torch.cuda.is_available():
        write(
            args.out / "summary.json",
            {
                "status": "NOT_RUN",
                "reason": "CUDA is unavailable; no fallback",
                "gpu_agreement": "NOT_RUN",
                "hosted_reset_drive": "NOT_RUN",
            },
        )
        raise SystemExit(2)
    results = []
    for name, recipe, execution in cases(ROOT):
        for task_id in (0, 1):
            folder = args.out / f"{name}-{task_id}"
            folder.mkdir()
            write(folder / "recipe.json", asdict(recipe))
            started = time.perf_counter()
            row = {
                "family": name,
                "task_id": task_id,
                "execution_scope": execution,
                "seed": 31,
                "status": "STARTED",
            }
            try:
                cpu = p.generate_task(recipe, seed=31, task_id=task_id, device="cpu")
                task = p.generate_task(recipe, seed=31, task_id=task_id, device=args.device)
                assert task.inputs.device.type == args.device
                assert task.targets.device.type == args.device
                row["cpu_device_agreement"] = comparisons(cpu, task, exact=args.device == "cpu")
                replay = p.generate_task(
                    p.recipe_from_dict(asdict(recipe)), seed=31, task_id=task_id, device=args.device
                )
                row["same_device_replay"] = comparisons(task, replay, exact=True)
                request = g.RunRequest(
                    recipe,
                    seed=31,
                    start=task_id,
                    count=1,
                    group_size=1,
                    max_seconds=120,
                    max_bytes=64_000_000,
                    device=args.device,
                )
                result = g.run_generation(request, folder / "offline")
                assert result.completed == 1
                assert result.failed == 0
                archive = next((folder / "offline").rglob("data-*.zip"))
                saved = next(g.load_group(archive))
                row["saved_archive"] = comparisons(task, saved, exact=True)
                digest = hashlib.sha256(archive.read_bytes()).hexdigest()
                assert g.run_generation(request, folder / "offline").attempted == 0
                assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
                row["first_four_rows"] = {
                    "inputs": task.inputs[:4].cpu().tolist(),
                    "targets": task.targets[:4].cpu().tolist(),
                    "scores": task.scores[:4].cpu().tolist(),
                }
                row.update(
                    status="PASS",
                    source_task_id=task.source_task_id,
                    archive_sha256=digest,
                    archive_bytes=archive.stat().st_size,
                    tensor_devices={
                        key: getattr(task, key).device.type
                        for key in ("inputs", "targets", "scores")
                    },
                )
            except Exception as error:
                row.update(status="FAILED", reason=f"{type(error).__name__}: {error}")
            row["generation_replay_archive_resume_seconds"] = time.perf_counter() - started
            write(folder / "result.json", row)
            results.append(row)
            print(name, task_id, row["status"], flush=True)
    write(
        args.out / "summary.json",
        {
            "status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAILED",
            "cases": results,
            "trained": 0,
            "gpu_agreement": "MEASURED" if args.device == "cuda" else "NOT_RUN",
            "hosted_reset_drive": "NOT_RUN",
            "full_100M_execution": "NOT_RUN",
        },
    )
    raise SystemExit(any(r["status"] != "PASS" for r in results))


if __name__ == "__main__":
    main()
