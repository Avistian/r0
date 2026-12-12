"""Pure offline admission and explicit cost inputs for a finite qualification."""

import hashlib
import json
import math
from typing import Any, cast

from modal_a100_qualification.stage_budget import qualification_schedule

RESOURCE_KEYS = {
    "mode",
    "cpu_cores",
    "memory_mib",
    "ephemeral_disk_mib",
    "workspace_bytes",
    "retained_bytes",
    "cpu_seconds",
    "gpu_seconds",
    "startup_seconds",
    "step_seconds",
    "benchmark_seconds",
    "artifact_sync_seconds",
    "repetitions",
    "minimum_datasets",
    "max_estimated_cost",
}
PRICE_KEYS = {
    "currency",
    "rate_source",
    "cpu_allocation_cost_per_hour",
    "gpu_allocation_cost_per_hour",
    "storage_cost_per_gib_hour",
    "retention_hours",
    "transfer_cost",
    "image_build_cost_allowance",
}
RUNTIME_POLICY: dict[str, Any] = {
    "version": "modal-a100-runner-v6",
    "replay_policy": "cpu-audit-sha256-v1",
    "stage_budget_policy": "complete-sustained-schedule-v1",
    "source_transport": "sha256-bound-tar-preserving-git-file-types-v1",
    "python": "3.12",
    "system_packages": ["git"],
    "packages": [
        "numpy==2.5.5",
        "torch==2.15.0",
        "scipy==1.18.1",
        "scikit-learn==1.9.1",
        "xgboost-cpu==3.4.1",
        "wandb==0.31.3",
    ],
    "gpu": "A100-80GB",
    "retries": 0,
    "min_containers": 0,
    "max_containers": 1,
    "buffer_containers": 0,
    "scaledown_window": 2,
    "serialized": True,
    "volume_version": 2,
    "single_use_containers": True,
    "include_source": False,
}


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate_public(run: dict[str, Any]) -> None:
    """Use the real public constructors offline; this performs no generation."""
    from r0.modules.delivery import Manifest
    from r0.modules.model import LearnerConfig
    from r0.modules.training import TrainingConfig

    Manifest.from_document(run["manifest"])
    settings: dict[str, Any] = dict(run["training"])
    settings["model"] = LearnerConfig(**settings["model"])
    TrainingConfig(**settings)


def positive(value: object, name: str, *, integer: bool = False, zero: bool = False) -> float:
    if type(value) not in ((int,) if integer else (int, float)):
        raise ValueError(f"{name} must be an explicit number")
    number = float(cast(int | float, value))
    if not math.isfinite(number) or (number < 0 if zero else number <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def validate_documents(
    run: dict[str, Any], resources: dict[str, Any], prices: dict[str, Any]
) -> dict[str, Any]:
    stop_after = run.get("qualification_stop_after", "gpu")
    if stop_after not in ("cpu", "gpu"):
        raise ValueError("qualification_stop_after must be exactly cpu or gpu")
    if set(resources) != RESOURCE_KEYS or set(prices) != PRICE_KEYS:
        raise ValueError("supply the documented resource and price keys exactly")
    if resources["mode"] not in ("smoke", "sustained"):
        raise ValueError("mode must explicitly be smoke or sustained")
    for key in RESOURCE_KEYS - {"mode", "max_estimated_cost"}:
        positive(resources[key], key, integer=True)
    positive(resources["max_estimated_cost"], "max_estimated_cost")
    if not 1 <= resources["cpu_cores"] <= 64:
        raise ValueError("CPU allocation must be 1..64 physical cores")
    if not 1024 <= resources["memory_mib"] <= 1024**2:
        raise ValueError("memory must be 1..1024 GiB in explicit MiB")
    if not 512 * 1024 <= resources["ephemeral_disk_mib"] <= 3 * 1024**2:
        raise ValueError("ephemeral disk must be 524288..3145728 MiB (512 GiB..3 TiB)")
    for phase in ("cpu_seconds", "gpu_seconds"):
        if resources[phase] + resources["artifact_sync_seconds"] > 86400:
            raise ValueError("phase plus evidence retention must fit the 24-hour function timeout")
    if resources["startup_seconds"] > 1800:
        raise ValueError("startup allowance exceeds this runner's 30-minute bound")
    if (
        resources["artifact_sync_seconds"] < 30
        or min(resources["cpu_seconds"], resources["gpu_seconds"]) < 30
    ):
        raise ValueError("phase/retention allowances must include cleanup and receipt margins")
    if resources["step_seconds"] > min(resources["cpu_seconds"], resources["gpu_seconds"]):
        raise ValueError("step allowance exceeds phase allowance")
    if resources["benchmark_seconds"] >= resources["step_seconds"]:
        raise ValueError("benchmark allowance must leave teardown time within its step")
    if resources["workspace_bytes"] > resources["ephemeral_disk_mib"] * 1024**2:
        raise ValueError("workspace allowance exceeds requested ephemeral capacity")
    if resources["retained_bytes"] < 2 * resources["workspace_bytes"]:
        raise ValueError(
            "retention must cover immutable preparation plus final/failed GPU snapshot"
        )
    if resources["mode"] == "sustained" and resources["repetitions"] < 3:
        raise ValueError("sustained supply comparison needs at least three repeats")
    if resources["mode"] == "sustained" and resources["repetitions"] != 3:
        raise ValueError("existing sustained benchmarks require exactly three repeats")
    if resources["benchmark_seconds"] > (86400 if resources["mode"] == "sustained" else 3600):
        raise ValueError("benchmark allowance exceeds the explicit-policy ceiling")
    for key in PRICE_KEYS - {"currency", "rate_source"}:
        positive(
            prices[key],
            key,
            zero=key
            not in (
                "cpu_allocation_cost_per_hour",
                "gpu_allocation_cost_per_hour",
                "retention_hours",
            ),
        )
    if any(
        type(prices[key]) is not str or not prices[key].strip()
        for key in ("currency", "rate_source")
    ):
        raise ValueError("currency and actual quote provenance are required")
    training = run["training"]
    if training["device"] != "cuda" or training["model"]["execution_profile"] != "a100-v1":
        raise ValueError("supplied production configuration must request CUDA and a100-v1")
    if training.get("tracking") not in (None, "disabled"):
        raise ValueError("qualification must disable external tracking")
    if training["max_memory_gib"] * 1024 > resources["memory_mib"]:
        raise ValueError("training memory allowance exceeds explicit host allocation")
    if training["max_wall_seconds"] >= resources["step_seconds"]:
        raise ValueError("training allowance must leave teardown time within its step")
    tasks, batch = run["manifest"]["tasks"], run["batch_datasets"]
    positive(batch, "batch_datasets", integer=True)
    if resources["mode"] == "sustained" and batch > 256:
        raise ValueError(
            "existing supply benchmark batch domain is 1..256; use a separate explicit plan"
        )
    if not tasks or len(tasks) != training["max_steps"] * batch:
        raise ValueError("manifest must exactly cover the frozen optimizer schedule")
    if len({digest(task) for task in tasks}) != len(tasks):
        raise ValueError("manifest must retain unique task request identities")
    if any(
        task["request"].get("device", "cpu") != "cpu" or task["request"]["count"] != 1
        for task in tasks
    ):
        raise ValueError("qualification requires individually identified CPU-produced tasks")
    if resources["mode"] == "sustained" and training["max_steps"] < 10:
        raise ValueError("sustained prepared paths need two warmup plus eight measured updates")
    rolling = cast(dict[str, Any], run.get("rolling"))
    if (
        type(rolling) is not dict
        or set(rolling)
        - {
            "startup_datasets",
            "batching",
            "dataset_bytes_upper",
            "metadata_bytes",
        }
        or not {"startup_datasets", "dataset_bytes_upper"} <= set(rolling)
    ):
        raise ValueError(
            "explicit rolling startup, byte bound and optional metadata reserve required"
        )
    for key, value in rolling.items():
        if key == "batching":
            if value not in ("ordered", "ready-first"):
                raise ValueError("rolling batching must be ordered or ready-first")
        else:
            positive(value, f"rolling.{key}", integer=True)
    if (
        not batch <= rolling["startup_datasets"] <= len(tasks)
        or rolling["startup_datasets"] % batch
    ):
        raise ValueError("rolling startup must contain complete scheduled batches")
    positive(run["storage_bytes"], "storage_bytes", integer=True)
    if 3 * run["storage_bytes"] >= resources["workspace_bytes"]:
        raise ValueError("workspace must reserve replay, compact, rolling and extra evidence space")
    if rolling["startup_datasets"] * rolling["dataset_bytes_upper"] > run["storage_bytes"]:
        raise ValueError("declared rolling startup exceeds inventory byte cap")
    schedule = qualification_schedule(run, resources)
    gpu_allocation_seconds = (
        resources["gpu_seconds"] + resources["startup_seconds"] + resources["artifact_sync_seconds"]
        if stop_after == "gpu"
        else 0
    )
    estimate = (
        (
            resources["cpu_seconds"]
            + resources["startup_seconds"]
            + resources["artifact_sync_seconds"]
        )
        * prices["cpu_allocation_cost_per_hour"]
        / 3600
        + gpu_allocation_seconds * prices["gpu_allocation_cost_per_hour"] / 3600
        + resources["retained_bytes"]
        / 1024**3
        * prices["retention_hours"]
        * prices["storage_cost_per_gib_hour"]
        + prices["transfer_cost"]
        + prices["image_build_cost_allowance"]
    )
    if not math.isfinite(estimate) or estimate > resources["max_estimated_cost"]:
        raise ValueError("declared allocation scenario exceeds caller cost allowance")
    return {
        "version": "modal-a100-qualification-v1",
        "status": "NOT_RUN",
        "gpu": "A100-80GB",
        "execution_scope": "CPU_PREPARATION_ONLY" if stop_after == "cpu" else "FULL_PIPELINE",
        "gpu_allocation_scenario_seconds": gpu_allocation_seconds,
        "run_sha256": digest(run),
        "resources_sha256": digest(resources),
        "prices_sha256": digest(prices),
        "mode": resources["mode"],
        "batch_datasets": batch,
        "datasets": len(tasks),
        "estimated_allocation_scenario_cost": estimate,
        "currency": prices["currency"],
        "actual_billed_cost": "NOT_MEASURED",
        "storage_recommendation": "NOT_MEASURED",
        "minimum_measured_updates": 8,
        "minimum_measured_seconds": 60,
        "cleanup_reserve_seconds": 10,
        "receipt_commit_reserve_seconds": 15,
        "runtime_policy": json.loads(canonical(RUNTIME_POLICY)),
        "stage_schedule": schedule,
        "qualification_protocol": "ROLLING_SCALING_ONLY"
        if "rolling_scaling" in run
        else "STANDARD",
        "cost_scope": (
            "Declared caps and caller quotes; not a provider invoice or hard billing cap. "
            "Image build is a caller allowance; reconcile provider billing and retention."
        ),
        "batch_scope": (
            "Frozen supplied batch; tuning requires separate explicitly frozen candidate plans."
        ),
    }
