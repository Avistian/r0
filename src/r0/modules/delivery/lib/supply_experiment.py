"""A sustained, bounded CPU-producer / GPU-trainer capacity experiment."""

import json
import logging
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.report import write_json
from r0.modules.delivery.lib.supervision import supervised
from r0.modules.delivery.lib.supply_compare import compare_supply_attempts
from r0.modules.delivery.lib.supply_profile import profile_markdown
from r0.modules.delivery.lib.workload import build_manifest
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig


def run_supply_experiment(
    out: Path,
    *,
    device: str = "cpu",
    max_seconds: float = 300,
    repetitions: int = 3,
    warmup_seconds: float | None = None,
    measure_seconds: float | None = None,
    min_updates: int | None = None,
    manifest: Manifest | None = None,
    training_config: TrainingConfig | None = None,
    batch_sizes: tuple[int, ...] | None = None,
    min_datasets: int = 256,
    storage_bytes: int = 5 * 2**30,
) -> dict[str, Any]:
    if (
        device not in ("cpu", "cuda")
        or not math.isfinite(max_seconds)
        or not 0 < max_seconds <= 3600
    ):
        raise ValueError("supply experiment requires CPU/CUDA and at most 3600 seconds")
    if type(repetitions) is not int or not 1 <= repetitions <= 3:
        raise ValueError("repetitions must be 1..3")
    warmup = (10.0 if device == "cuda" else 0.2) if warmup_seconds is None else warmup_seconds
    duration = (60.0 if device == "cuda" else 2.0) if measure_seconds is None else measure_seconds
    minimum = (8 if device == "cuda" else 16) if min_updates is None else min_updates
    if any(not math.isfinite(v) or v <= 0 for v in (warmup, duration)):
        raise ValueError("warmup and measurement duration must be positive and finite")
    if type(minimum) is not int or minimum <= 0:
        raise ValueError("minimum updates must be a positive integer")
    batches = batch_sizes or ((1, 8, 32, 128, 256) if device == "cuda" else (1, 4))
    if (
        not batches
        or any(type(b) is not int or not 1 <= b <= 256 for b in batches)
        or tuple(sorted(set(batches))) != batches
    ):
        raise ValueError("batch sizes must be unique increasing integers in 1..256")
    if type(min_datasets) is not int or min_datasets < 1:
        raise ValueError("minimum dataset count must be positive")
    if type(storage_bytes) is not int or storage_bytes < 1:
        raise ValueError("storage limit must be positive")
    if training_config is not None and training_config.device != device:
        raise ValueError("training configuration device must match experiment device")
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    plan = manifest or build_manifest(small=device == "cpu")
    config = training_config or TrainingConfig(
        device=device,
        model=LearnerConfig.colab() if device == "cuda" else LearnerConfig(max_queries=8),
        max_steps=1000000,
        max_wall_seconds=max_seconds,
        max_memory_gib=8,
        tracking="disabled",
    )
    cpu_count = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (out / "source.patch").write_text(
        subprocess.check_output(
            ["git", "diff", "HEAD", "--", "src", "scripts", "pyproject.toml"], text=True
        )
    )
    write_json(
        out / "environment.json",
        {
            "revision": revision,
            "dirty": subprocess.check_output(["git", "status", "--porcelain"], text=True),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": cpu_count,
            "device": device,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "max_seconds": max_seconds,
            "memory_gib": config.max_memory_gib,
            "gpu_memory_fraction": 0.75,
            "storage_bytes": storage_bytes,
            "training": asdict(config),
        },
    )
    write_json(out / "manifest.json", plan.document())
    attempts: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    stop_reason: str | None = None
    deadline = started + max_seconds * 0.9

    def launch(
        name: str, settings: dict[str, Any], *, phase: str, repeat: int = 0
    ) -> dict[str, Any] | None:
        nonlocal stop_reason
        phase_deadline = (
            min(deadline, started + max_seconds * 0.2) if phase == "batch-pilot" else deadline
        )
        remaining = phase_deadline - time.monotonic()
        if stop_reason or remaining <= 0:
            unsupported.append(
                {
                    "condition": name,
                    "phase": phase,
                    "repeat": repeat,
                    "reason": stop_reason or "phase allowance exhausted",
                }
            )
            return None
        reserved = min(
            remaining, 3 * (settings["warmup_seconds"] + settings["measure_seconds"]) + 60
        )
        path = f"{len(attempts):03d}-{phase}-{name}-{repeat}"
        document = {
            "action": "supply",
            "manifest": plan.document(),
            "training": {
                **asdict(config),
                "max_wall_seconds": reserved,
                # Target max_steps describes the later finite training segment.
                # Benchmark repeats have their own bounded update allowance.
                "max_steps": 1_000_000,
            },
            "supply": settings,
        }
        logging.getLogger(__name__).info(
            "Starting %s %s repeat %s (batch=%s)", phase, name, repeat, settings["batch_size"]
        )
        result = supervised(
            document,
            out / path,
            seconds=reserved,
            memory_gib=config.max_memory_gib,
            storage_bytes=storage_bytes,
            root=out,
        )
        report_path = out / path / "report.json"
        if report_path.exists():
            result["report"] = json.loads(report_path.read_text())
        result.update(condition=name, phase=phase, repeat=repeat, path=path, settings=settings)
        logging.getLogger(__name__).info(
            "Finished %s: %s in %.1fs", name, result["status"], result["seconds"]
        )
        attempts.append(result)
        write_json(out / "attempts.json", attempts)
        if result["reason"] in ("host-memory limit", "gpu-memory limit", "storage limit"):
            stop_reason = result["reason"]
        return result

    pilots: list[dict[str, Any]] = []
    gpu_total = torch.cuda.get_device_properties(0).total_memory if device == "cuda" else 0  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType] -- upstream torch stub
    for batch in batches:
        if pilots and gpu_total:
            last = pilots[-1]
            projected = (
                last["report"]["peak_gpu_bytes"] * batch / last["settings"]["batch_size"] * 1.5
            )
            if projected > gpu_total * 0.6:
                unsupported.append(
                    {
                        "batch_size": batch,
                        "phase": "batch-pilot",
                        "reason": "conservative GPU memory projection exceeds 60%",
                    }
                )
                break
        result = launch(
            f"batch-{batch}",
            {
                "mode": "resident",
                "workers": 1,
                "prefetch": 1,
                "batch_size": batch,
                "warmup_seconds": warmup,
                "measure_seconds": min(duration, 10),
                "min_updates": 8 if device == "cuda" else 4,
            },
            phase="batch-pilot",
        )
        if (
            result
            and result["status"] == "COMPLETED"
            and result.get("report", {}).get("status") == "COMPLETED"
        ):
            pilots.append(result)
        else:
            break
    selected = max(pilots, key=lambda a: a["report"]["targets_per_second"]) if pilots else None
    batch_size = selected["settings"]["batch_size"] if selected else 1
    minimum = max(minimum, math.ceil(min_datasets / batch_size)) if device == "cuda" else minimum
    common = {
        "batch_size": batch_size,
        "warmup_seconds": warmup,
        "measure_seconds": duration,
        "min_updates": minimum,
    }
    conditions: list[tuple[str, dict[str, Any]]] = [
        ("resident", {**common, "mode": "resident", "workers": 1, "prefetch": 1}),
        ("w1-q1", {**common, "mode": "stream", "workers": 1, "prefetch": 1}),
    ]
    for backend in ("threads", "processes"):
        for workers in (1, 2, 4):
            if workers > cpu_count:
                unsupported.append(
                    {
                        "backend": backend,
                        "workers": workers,
                        "reason": "exceeds visible CPU affinity",
                    }
                )
                continue
            # Compare backends at the same bounded queue depth. The prior hosted
            # run found no material benefit from queue 16 over queue 4.
            prefetch = 4
            host_peak = selected["peak_host_bytes"] if selected else 0
            per_task = (
                max(2**20, (host_peak - pilots[0]["peak_host_bytes"]) / max(1, batch_size - 1))
                if pilots
                else 2**20
            )
            producer_reserve = workers * 2**30 if backend == "processes" else 0
            if (
                host_peak + per_task * batch_size * (prefetch - 1) + producer_reserve
                > (config.max_memory_gib - 1) * 2**30
            ):
                unsupported.append(
                    {
                        "backend": backend,
                        "workers": workers,
                        "prefetch": prefetch,
                        "reason": "host memory projection exceeds allowance minus 1 GiB",
                    }
                )
                continue
            conditions.append(
                (
                    f"{backend}-w{workers}-q{prefetch}",
                    {
                        **common,
                        "mode": "stream",
                        "backend": backend,
                        "workers": workers,
                        "prefetch": prefetch,
                    },
                )
            )
    write_json(
        out / "plan.json",
        {
            "conditions": conditions,
            "repetitions": repetitions,
            "backend_comparison": "threads versus spawned processes; "
            "queue depth fixed at four batches",
            **common,
            "template_manifest": plan.identity,
            "batch_selection": "highest measured resident query targets/s among completed pilots",
        },
    )
    diagnostic = None
    if selected and not stop_reason:
        diagnostic = launch(
            "resident-trace",
            {
                **common,
                "mode": "resident",
                "workers": 1,
                "prefetch": 1,
                "profile": True,
                "measure_seconds": 0.001,
                "min_updates": 1,
            },
            phase="diagnostic",
        )
    if selected and not stop_reason:
        for repeat in range(repetitions):
            for name, settings in conditions[repeat:] + conditions[:repeat]:
                launch(name, settings, phase="comparison", repeat=repeat)
                if stop_reason:
                    break
            if stop_reason:
                break
    measured = [a for a in attempts if a["phase"] == "comparison"]
    complete = (
        bool(diagnostic and diagnostic["status"] == "COMPLETED")
        and len(measured) == repetitions * len(conditions)
        and all(
            a["status"] == "COMPLETED" and a.get("report", {}).get("status") == "COMPLETED"
            for a in measured
        )
    )
    comparisons = compare_supply_attempts(measured, device=device, min_datasets=min_datasets)
    if not complete:
        for row in comparisons.values():
            row["verdict"] = "INSUFFICIENT_EVIDENCE"
    summary: dict[str, Any] = {
        "experiment": "sustained-supply",
        "status": "COMPLETED" if complete else "INCOMPLETE",
        "seconds": time.monotonic() - started,
        "device": device,
        "selected_batch_size": batch_size,
        "minimum_datasets": min_datasets,
        "manifest_identity": plan.identity,
        "operator_profile": json.loads(
            (out / diagnostic["path"] / "operator-profile.json").read_text()
        )
        if diagnostic and (out / diagnostic["path"] / "operator-profile.json").exists()
        else None,
        "diagnostic_path": diagnostic["path"] if diagnostic else None,
        "conditions": comparisons,
        "attempts": attempts,
        "unsupported": unsupported,
        "stop_reason": stop_reason,
        "rule": "Three repeats, each >=60 measured seconds, >=8 updates "
        f"and >={min_datasets} datasets. "
        "KEEPS_UP requires "
        "min(stream rate)/max(reference rate)>=0.95, every wait fraction<=0.05, "
        "fresh tasks, production during measurement >=95% of consumption, "
        "and observed generation/training overlap. "
        "Descriptive thresholds, not a significance test.",
        "scope": "Recorded shared trainer configuration and manifest; not maximum GPU occupancy, "
        "a production-scale claim or a learning-quality comparison. Resident reference reuses "
        "a prepared balanced dataset pool; streaming creates fresh task IDs at matching shapes. "
        "Setup, warmup and teardown excluded from steady throughput "
        "but charged to total allowance.",
        "hosted_execution": "USER_STARTED" if device == "cuda" else "NOT_RUN",
    }
    write_json(out / "report.json", summary)
    lines = [
        "# Sustained CPU-to-GPU supply",
        "",
        f"Status: {summary['status']}",
        f"Selected datasets per optimizer update: {batch_size}",
        "",
        "| Condition | Verdict | Median query targets/s | Worst wait fraction |",
        "| --- | --- | ---: | ---: |",
    ]
    for name, row in comparisons.items():
        rate, wait = row["median_targets_per_second"], row["max_data_wait_fraction"]
        rate_text, wait_text = (
            (f"{rate:.2f}" if rate else "missing"),
            (f"{wait:.3f}" if wait is not None else "missing"),
        )
        lines.append(f"| {name} | {row['verdict']} | {rate_text} | {wait_text} |")
    profiles = profile_markdown(measured)
    (out / "profiles.md").write_text(profiles)
    lines.extend(["", summary["rule"], "", summary["scope"], "", profiles])
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return summary
