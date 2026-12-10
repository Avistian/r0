"""A sustained, bounded CPU-producer / GPU-trainer capacity experiment."""

import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from r0.modules.delivery.lib.report import write_json
from r0.modules.delivery.lib.supervision import supervised
from r0.modules.delivery.lib.supply_compare import compare_supply_attempts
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
    minimum = (256 if device == "cuda" else 16) if min_updates is None else min_updates
    if any(not math.isfinite(v) or v <= 0 for v in (warmup, duration)):
        raise ValueError("warmup and measurement duration must be positive and finite")
    if type(minimum) is not int or minimum <= 0:
        raise ValueError("minimum updates must be a positive integer")
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    plan = build_manifest(small=device == "cpu")
    config = TrainingConfig(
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
            "memory_gib": 8,
            "gpu_memory_fraction": 0.75,
            "storage_bytes": 5 * 2**30,
            "training": asdict(config),
        },
    )
    write_json(out / "manifest.json", plan.document())
    conditions: list[tuple[str, dict[str, Any]]] = [
        ("resident", {"mode": "resident", "workers": 1, "prefetch": 1}),
        ("w1-q1", {"mode": "stream", "workers": 1, "prefetch": 1}),
    ]
    unsupported: list[dict[str, Any]] = []
    for workers in (1, 2, 4):
        if workers > cpu_count:
            unsupported.append({"workers": workers, "reason": "exceeds visible CPU affinity"})
            continue
        for prefetch in (4, 16):
            conditions.append(
                (
                    f"w{workers}-q{prefetch}",
                    {"mode": "stream", "workers": workers, "prefetch": prefetch},
                )
            )
    write_json(
        out / "plan.json",
        {
            "conditions": conditions,
            "repetitions": repetitions,
            "warmup_seconds": warmup,
            "measure_seconds": duration,
            "min_updates": minimum,
            "template_manifest": plan.identity,
        },
    )
    attempts: list[dict[str, Any]] = []
    stop_reason = None
    # Leave ten percent of the original aggregate allowance for evidence transfer.
    deadline = started + max_seconds * 0.9
    for repeat in range(repetitions):
        for name, settings in conditions[repeat:] + conditions[:repeat]:
            remaining = deadline - time.monotonic()
            if stop_reason or remaining <= 0:
                stop_reason = stop_reason or "aggregate execution allowance exhausted"
                break
            reserved = min(remaining, 2 * (warmup + duration) + 60)
            path = f"{len(attempts):03d}-supply-{name}-{repeat}"
            document = {
                "action": "supply",
                "manifest": plan.document(),
                "training": {**asdict(config), "max_wall_seconds": reserved},
                "supply": {
                    **settings,
                    "warmup_seconds": warmup,
                    "measure_seconds": duration,
                    "min_updates": minimum,
                },
            }
            result = supervised(
                document,
                out / path,
                seconds=reserved,
                memory_gib=8,
                storage_bytes=5 * 2**30,
                root=out,
            )
            report_path = out / path / "report.json"
            if report_path.exists():
                result["report"] = json.loads(report_path.read_text())
            result.update(condition=name, repeat=repeat, path=path, settings=settings)
            attempts.append(result)
            write_json(out / "attempts.json", attempts)
            if result["reason"] in ("host-memory limit", "gpu-memory limit", "storage limit"):
                stop_reason = result["reason"]
        if stop_reason:
            break
    complete = len(attempts) == repetitions * len(conditions) and all(
        a["status"] == "COMPLETED" and a.get("report", {}).get("status") == "COMPLETED"
        for a in attempts
    )
    comparisons = compare_supply_attempts(attempts, device=device)
    if not complete:
        for row in comparisons.values():
            row["verdict"] = "INSUFFICIENT_EVIDENCE"
    summary: dict[str, Any] = {
        "experiment": "sustained-supply",
        "status": "COMPLETED" if complete else "INCOMPLETE",
        "seconds": time.monotonic() - started,
        "device": device,
        "conditions": comparisons,
        "attempts": attempts,
        "unsupported": unsupported,
        "stop_reason": stop_reason,
        "rule": "Three repeats, each >=60 measured seconds and >=256 updates. KEEPS_UP requires "
        "min(stream rate)/max(reference rate)>=0.95, every wait fraction<=0.05, "
        "fresh tasks and observed generation/training overlap. "
        "Descriptive thresholds, not a significance test.",
        "scope": "Current shared trainer and eight-stratum workload; not maximum GPU occupancy, "
        "a production-scale claim or a learning-quality comparison. Resident reference reuses "
        "one prepared task per stratum; streaming creates fresh task IDs at matching shapes. "
        "Setup, warmup and teardown excluded from steady throughput "
        "but charged to total allowance.",
        "hosted_execution": "USER_STARTED" if device == "cuda" else "NOT_RUN",
    }
    write_json(out / "report.json", summary)
    lines = [
        "# Sustained CPU-to-GPU supply",
        "",
        f"Status: {summary['status']}",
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
    lines.extend(["", summary["rule"], "", summary["scope"]])
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return summary
