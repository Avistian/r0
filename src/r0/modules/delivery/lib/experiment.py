"""A bounded pilot, rotated comparison matrix and recovery packet."""

import math
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from r0.modules.delivery.lib.attempt_budget import plan_benchmark_budget, validate_attempt_budgets
from r0.modules.delivery.lib.comparison import compare_attempts
from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.report import write_json
from r0.modules.delivery.lib.supervision import supervised
from r0.modules.delivery.lib.workload import build_manifest
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig


def run_delivery_experiment(
    out: Path,
    *,
    device: str = "cpu",
    max_seconds: float = 300,
    repetitions: int = 3,
    memory_gib: float = 8,
    manifest: Manifest | None = None,
    training_config: TrainingConfig | None = None,
    batch_datasets: int = 1,
    storage_bytes: int = 5 * 2**30,
    attempt_budgets: dict[str, float] | None = None,
) -> dict[str, Any]:
    if device not in ("cpu", "cuda"):
        raise ValueError("delivery experiment requires CPU or CUDA")
    if type(repetitions) is not int or not 1 <= repetitions <= 3:
        raise ValueError("repetitions must be 1..3")
    attempt_budgets = validate_attempt_budgets(
        "delivery", attempt_budgets, max_seconds, repetitions
    )
    budget_plan = (
        plan_benchmark_budget("delivery", attempt_budgets, repetitions=repetitions)
        if attempt_budgets is not None
        else None
    )
    if training_config is not None:
        device = training_config.device
        memory_gib = training_config.max_memory_gib
    if device not in ("cpu", "cuda"):
        raise ValueError("delivery experiment requires CPU or CUDA")
    if not math.isfinite(memory_gib) or memory_gib <= 0:
        raise ValueError("host memory cap must be positive")
    if type(storage_bytes) is not int or storage_bytes <= 0:
        raise ValueError("storage_bytes must be positive")
    if type(batch_datasets) is not int or batch_datasets < 1:
        raise ValueError("batch_datasets must be positive")
    if manifest is not None and len(manifest.tasks) % batch_datasets:
        raise ValueError("manifest must contain complete dataset batches")
    if manifest is not None and len(manifest.tasks) // batch_datasets < 2:
        raise ValueError("target comparison requires at least two updates for recovery")
    if manifest is None and batch_datasets != 1:
        raise ValueError("batched comparison requires an explicit manifest")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    worker_deadline = (
        start + max_seconds - (budget_plan["cleanup_seconds"] if budget_plan is not None else 0)
    )
    remaining_attempt_seconds = (
        budget_plan["required_seconds"] - budget_plan["overhead_seconds"]
        if budget_plan is not None
        else 0.0
    )
    model = LearnerConfig(max_queries=8) if device == "cpu" else LearnerConfig.colab()
    config = training_config or TrainingConfig(
        device=device,
        model=model,
        max_wall_seconds=max_seconds,
        max_memory_gib=memory_gib,
        tracking="disabled",
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    (out / "source.patch").write_text(
        subprocess.check_output(
            ["git", "diff", "HEAD", "--", "src", "scripts", "pyproject.toml"], text=True
        )
    )
    write_json(
        out / "environment.json",
        {
            "revision": revision,
            "dirty": dirty,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "device": device,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "max_seconds": max_seconds,
            "attempt_budgets": attempt_budgets,
            "budget_plan": budget_plan,
            "memory_gib": memory_gib,
            "gpu_memory_fraction": 0.75,
            "storage_bytes": storage_bytes,
            "batch_datasets": batch_datasets,
            "training": asdict(config),
            "repetitions": repetitions,
        },
    )
    attempts: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []

    aggregate_stop: str | None = None

    def attempt(
        phase: str,
        plan: Manifest,
        settings: dict[str, Any],
        *,
        condition: str,
        repeat: int = 0,
        action: str = "case",
        deadline: float,
    ) -> dict[str, Any] | None:
        nonlocal aggregate_stop, remaining_attempt_seconds
        if aggregate_stop:
            unsupported.append(
                {
                    "phase": phase,
                    "condition": condition,
                    "repeat": repeat,
                    "reason": f"aggregate stop: {aggregate_stop}",
                }
            )
            return None
        if attempt_budgets is not None:
            remaining = attempt_budgets[phase]
            available = worker_deadline - time.monotonic()
            if available < remaining_attempt_seconds:
                unsupported.append(
                    {
                        "phase": phase,
                        "condition": condition,
                        "repeat": repeat,
                        "reason": "insufficient remaining allowance for full planned reservations",
                        "requested_seconds": remaining,
                        "remaining_reserved_seconds": remaining_attempt_seconds,
                        "available_seconds": max(0.0, available),
                    }
                )
                return None
            remaining_attempt_seconds -= remaining
        else:
            remaining = min(start + max_seconds, deadline) - time.monotonic()
        if remaining <= 0:
            unsupported.append(
                {
                    "phase": phase,
                    "condition": condition,
                    "repeat": repeat,
                    "reason": "phase budget exhausted",
                }
            )
            return None
        name = f"{len(attempts):03d}-{phase}-{condition}-{repeat}"
        document = {
            "action": action,
            "manifest": plan.document(),
            "training": {**asdict(config), "max_wall_seconds": remaining},
            "delivery": {
                "cache_bytes": min(2**30, storage_bytes),
                **settings,
                "batch_datasets": batch_datasets,
                "storage_bytes": storage_bytes,
            },
            "recovery": {"batch_datasets": batch_datasets, "storage_bytes": storage_bytes},
        }
        result = supervised(
            document,
            out / name,
            seconds=remaining,
            memory_gib=memory_gib,
            storage_bytes=storage_bytes,
            root=out,
        )
        result.update(phase=phase, condition=condition, repeat=repeat, path=name, settings=settings)
        if result["reason"] in ("host-memory limit", "gpu-memory limit", "storage limit"):
            aggregate_stop = result["reason"]
        attempts.append(result)
        write_json(out / "attempts.json", attempts)
        return result

    pilot = manifest or build_manifest(small=device == "cpu")
    pilot_end = worker_deadline if attempt_budgets is not None else start + max_seconds / 6
    sizes: dict[str, int] = {}
    baseline: dict[str, Any] | None = None
    for compression in ("stored", "deflate"):
        result = attempt(
            "pilot",
            pilot,
            {"mode": "saved", "compression": compression, "passes": 1},
            condition=compression,
            deadline=pilot_end,
        )
        if result and result["status"] == "COMPLETED":
            sizes[compression] = result["report"]["peak_storage_bytes"]
            if compression == "stored":
                baseline = result
    tuning: list[dict[str, Any]] = []
    for workers in (1, 2, 4):
        for prefetch in (1, 4, 16):
            if workers > (os.cpu_count() or 1):
                unsupported.append(
                    {
                        "phase": "pilot",
                        "workers": workers,
                        "prefetch": prefetch,
                        "reason": "worker count exceeds visible CPUs",
                    }
                )
                continue
            result = attempt(
                "pilot",
                pilot,
                {"mode": "stream", "passes": 1, "workers": workers, "prefetch": prefetch},
                condition=f"w{workers}-q{prefetch}",
                deadline=pilot_end,
            )
            if result and result["status"] == "COMPLETED":
                tuning.append(result)
    selected = min(tuning, key=lambda r: r["seconds"]) if tuning else None
    tuning_settings = (
        {k: selected["settings"][k] for k in ("workers", "prefetch")}
        if selected
        else {"workers": 1, "prefetch": 1}
    )
    # Conservative pilot-based sizing; freeze before any measured comparison.
    per_stratum = 1
    if baseline and manifest is None:
        estimate = max(baseline["seconds"], 1.0) * 4 * 7 * repetitions * 2
        per_stratum = max(1, min(64, int((max_seconds * 2 / 3) / estimate)))
    manifest = manifest or build_manifest(per_stratum=per_stratum, small=device == "cpu")
    write_json(out / "manifest.json", manifest.document())
    conditions: list[tuple[str, dict[str, Any]]] = [("stream", {"mode": "stream"})]
    for compression in ("stored", "deflate"):
        fitted = min(
            storage_bytes,
            max(16384, math.ceil(sizes.get(compression, 2**20) * per_stratum * 1.1) + 8192),
        )
        conditions.append(
            (
                f"saved-{compression}",
                {"mode": "saved", "compression": compression, "cache_bytes": fitted},
            )
        )
        for name, allowance in (("fit", fitted), ("pressure", max(4096, fitted // 4))):
            conditions.append(
                (
                    f"cache-{compression}-{name}",
                    {"mode": "cache", "compression": compression, "cache_bytes": allowance},
                )
            )
    write_json(
        out / "plan.json",
        {
            "manifest": manifest.identity,
            "conditions": conditions,
            "tuning": tuning_settings,
            "attempt_budgets": attempt_budgets,
            "budget_plan": budget_plan,
            "per_stratum": per_stratum,
        },
    )
    comparison_end = (
        worker_deadline
        if attempt_budgets is not None
        else min(time.monotonic() + max_seconds * 2 / 3, start + max_seconds * 5 / 6)
    )
    if baseline and len(sizes) == 2:
        for repeat in range(repetitions):
            rotated = conditions[repeat:] + conditions[:repeat]
            for name, settings in rotated:
                attempt(
                    "comparison",
                    manifest,
                    {**settings, **tuning_settings, "passes": 4},
                    condition=name,
                    repeat=repeat,
                    deadline=comparison_end,
                )
    else:
        unsupported.append({"phase": "comparison", "reason": "pilot calibration incomplete"})
    recovery = attempt(
        "recovery",
        pilot,
        {},
        condition="workers-and-archives",
        action="recovery",
        deadline=(
            worker_deadline
            if attempt_budgets is not None
            else min(start + max_seconds, time.monotonic() + max_seconds / 6)
        ),
    )
    comparison = compare_attempts(out, attempts)
    completed = [a for a in attempts if a["phase"] == "comparison" and a["status"] == "COMPLETED"]
    status = (
        "COMPLETED"
        if len(completed) == 7 * repetitions
        and recovery
        and recovery["status"] == "COMPLETED"
        and comparison["cross_mode_identity"]
        else "INCOMPLETE"
    )
    summary: dict[str, Any] = {
        **comparison,
        "status": status,
        "seconds": time.monotonic() - start,
        "profile": "local-correctness" if device == "cpu" else "user-target-measurement",
        "batch_datasets": batch_datasets,
        "attempt_budgets": attempt_budgets,
        "budget_plan": budget_plan,
        "training": asdict(config),
        "attempts": attempts,
        "unsupported": unsupported,
        "tuning_selected": tuning_settings,
        "pilot_count_per_stratum": per_stratum,
        "hosted_execution": "NOT_RUN" if device == "cpu" else "USER_STARTED",
        "native_order": "Same ordered task sequence; no separate reordered stream.",
        "monetary_cost": "NOT_MEASURED: no price model declared",
        "transfer_cost": "NOT_MEASURED: local-disk benchmark; see transfer command",
        "projection_100M": "NOT_MEASURED; no production readiness claim",
    }
    if status != "COMPLETED" or device == "cpu":
        summary["recommendation"] = "INSUFFICIENT_EVIDENCE"
        for point in summary["matched_workload"].values():
            point["recommendation"] = "INSUFFICIENT_EVIDENCE"
    write_json(out / "report.json", summary)
    lines = [
        "# Task delivery measurements",
        "",
        f"Status: {status}",
        f"Profile: {summary['profile']}",
        "",
        "| Condition | Repeat | Status | Seconds incl. startup | Consumed targets |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for a in attempts:
        if a["phase"] == "comparison":
            lines.append(
                f"| {a['condition']} | {a['repeat']} | {a['status']} | "
                f"{a['seconds']:.3f} | {a.get('report', {}).get('consumed_targets', 0)} |"
            )
    lines.extend(
        [
            "",
            "See report.json for matched-cost prefixes, repeat ranges, condition-specific",
            "recommendations and unsupported regimes. Raw events and supervisor logs are",
            "retained per attempt. Transfers and 100M-task production are not measured.",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return summary
