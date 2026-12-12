"""Container-side composition. Invoked only by an explicitly user-launched runner."""

import hashlib
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from modal_a100_qualification.plan import digest, validate_documents
from modal_a100_qualification.rolling_scaling import prepare_configs, scaling_verdict
from modal_a100_qualification.source_archive import verify_source
from modal_a100_qualification.stage_budget import stage_deadline
from modal_a100_qualification.steps import phase_steps, prepared_verdict
from modal_a100_qualification.supervision import (
    run_command,
    snapshot,
    tree_bytes,
    verify_snapshot,
    write_json,
)
from modal_a100_qualification.telemetry import GPUTrace, hardware


def execute_phase(
    packet: dict[str, Any], phase: str, *, source: Path, volume: Path, commit: Callable[[], None]
) -> dict[str, Any]:
    started = time.monotonic()
    plan, run, resources, prices = (packet[key] for key in ("plan", "run", "resources", "prices"))
    baseline = validate_documents(run, resources, prices)
    if any(plan.get(key) != value for key, value in baseline.items()):
        raise ValueError("packet admission/configuration identity changed")
    if phase not in ("cpu", "gpu"):
        raise ValueError("unknown phase")
    identity = plan["protocol_sha256"]
    if (
        type(identity) is not str
        or len(identity) != 64
        or identity
        != digest({key: value for key, value in plan.items() if key != "protocol_sha256"})
    ):
        raise ValueError("remote packet protocol identity changed")
    retained = volume / identity
    retained.mkdir(parents=True, exist_ok=True)
    claim = retained / f"{phase}-started.json"
    with claim.open("x") as handle:
        handle.write(json.dumps({"status": "STARTED", "phase": phase, "plan": plan}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    commit()
    workspace = Path("/tmp/r0-a100-qualification") / identity
    deadline = started + resources[f"{phase}_seconds"] - plan["cleanup_reserve_seconds"]
    retention_deadline = (
        started
        + resources[f"{phase}_seconds"]
        + resources["artifact_sync_seconds"]
        - plan["receipt_commit_reserve_seconds"]
    )
    result: dict[str, Any] = {
        "status": "FAILED",
        "phase": phase,
        "protocol_sha256": identity,
        "source_revision": plan["source_revision"],
        "steps": [],
        "actual_billed_cost": "NOT_MEASURED",
        "artifact_status": "PENDING",
        "storage_recommendation": "NOT_MEASURED",
    }
    trace: GPUTrace | None = None
    try:
        result["source_verification_before"] = verify_source(source, plan["source_revision"])
        # Validate through public interfaces before any generation/learner execution.
        from r0.modules.delivery import Manifest
        from r0.modules.model import LearnerConfig
        from r0.modules.training import TrainingConfig

        Manifest.from_document(run["manifest"])
        training_values: dict[str, Any] = dict(run["training"])
        training_values["model"] = LearnerConfig(**training_values["model"])
        TrainingConfig(**training_values)
        result["hardware"] = hardware(gpu=phase == "gpu")
        if phase == "gpu":
            workspace.parent.mkdir(parents=True, exist_ok=True)
            trace = GPUTrace(workspace.with_name(identity + "-gpu-samples.csv"))
            result["telemetry_started_time_ns"] = time.time_ns()
        if workspace.exists():
            raise ValueError("ephemeral workspace already exists; no implicit retry")
        if phase == "gpu":
            prepared = json.loads((retained / "cpu-result.json").read_text())
            if prepared["status"] != "PREPARED" or prepared["artifact_status"] != "VERIFIED":
                raise ValueError("CPU preparation did not finish with verified artifacts")
            if (
                prepared["protocol_sha256"] != identity
                or prepared["source_revision"] != plan["source_revision"]
                or prepared["snapshot"]["sha256"]["inventory-audit.json"]
                != packet["cpu_audit_sha256"]
            ):
                raise ValueError("staged CPU audit differs from CPU function receipt")
            staged = retained / "cpu-snapshot"
            verify_snapshot(staged, prepared["snapshot"], deadline=deadline)
            result["staging"] = snapshot(
                staged, workspace, max_bytes=resources["workspace_bytes"], deadline=deadline
            )
        else:
            workspace.mkdir(parents=True)
        if "rolling_scaling" in run:
            prepare_configs(workspace, run, plan["stage_schedule"], create=phase == "cpu")
        write_json(workspace / "run.json", run)
        write_json(workspace / "plan.json", plan)
        write_json(workspace / "prices.json", prices)
        write_json(
            workspace / "delivery-pricing.json",
            {
                "currency": prices["currency"],
                "rate_source": prices["rate_source"],
                "allocation_cost_per_hour": prices["gpu_allocation_cost_per_hour"],
                "storage_cost_per_gib_hour": prices["storage_cost_per_gib_hour"],
            },
        )
        environment = {
            **os.environ,
            "PYTHONPATH": str(source / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        steps = phase_steps(phase, workspace, resources, run)
        for index, step in enumerate(steps):
            stage_end = stage_deadline(
                steps,
                index,
                now=time.monotonic(),
                phase_deadline=deadline,
                step_seconds=resources["step_seconds"],
                sustained=resources["mode"] == "sustained" or "rolling_scaling" in run,
            )
            row = {
                "name": step["name"],
                "started_time_ns": time.time_ns(),
                "status": "STARTED",
                "declared_stage_seconds": step["seconds"],
                "deadline_monotonic": stage_end,
            }
            result["steps"].append(row)
            write_json(retained / f"{phase}-progress.json", result)
            commit()
            if step["name"] in ("train-replay", "train-replay-diagnostic"):
                step["args"].extend(["--cpu-audit-sha256", packet["cpu_audit_sha256"]])
            row.update(
                run_command(
                    [sys.executable, str(source / "scripts" / step["script"]), *step["args"]],
                    cwd=source,
                    log=workspace / "logs" / f"{step['name']}.log",
                    workspace=workspace,
                    deadline=stage_end,
                    max_bytes=resources["workspace_bytes"],
                    environment=environment,
                )
            )
            row.update(status="COMPLETED", finished_time_ns=time.time_ns())
            if step["report"] is not None:
                path = workspace / step["report"]
                report = json.loads(path.read_text())
                row["reported_status"] = report.get("status")
                if step["name"] == "audit-inventory":
                    result["cpu_audit_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if "rolling_scaling" in run:
                prepare_configs(workspace, run, plan["stage_schedule"], create=False)
            if digest(json.loads((workspace / "run.json").read_text())) != plan["run_sha256"]:
                raise ValueError("stage modified frozen production configuration")
        result["source_verification_after"] = verify_source(source, plan["source_revision"])
        if phase == "cpu":
            audit = json.loads((workspace / "inventory-audit.json").read_text())
            if audit.get("status") != "AUDITED" or audit["verified_datasets"] != plan["datasets"]:
                raise ValueError("scheduled inventory audit is incomplete")
            if (
                hashlib.sha256((workspace / "inventory-audit.json").read_bytes()).hexdigest()
                != result["cpu_audit_sha256"]
            ):
                raise ValueError("CPU audit changed after validation")
            result.update(status="PREPARED", inventory_audit=audit)
        else:
            result.update(
                status="COMPLETED",
                qualification=(
                    scaling_verdict(workspace, run, plan["stage_schedule"]["config_sha256"])
                    if "rolling_scaling" in run
                    else prepared_verdict(workspace, mode=resources["mode"])
                ),
            )
    except BaseException as error:
        result.update(
            status="FAILED",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc()[-8000:],
        )
        if result["steps"] and result["steps"][-1]["status"] == "STARTED":
            result["steps"][-1].update(
                status="FAILED", error=str(error), finished_time_ns=time.time_ns()
            )
    finally:
        if trace is not None:
            try:
                result["gpu_telemetry"] = trace.close()
                if workspace.exists() and trace.path.exists():
                    trace.path.replace(workspace / "gpu-samples.csv")
            except BaseException as error:
                result.update(status="FAILED", telemetry_cleanup_error=str(error))
        if phase == "gpu" and "rolling_scaling" in run and workspace.exists():
            try:
                result["qualification"] = scaling_verdict(
                    workspace, run, plan["stage_schedule"]["config_sha256"], result["steps"]
                )
                write_json(workspace / "rolling-scaling-report.json", result["qualification"])
            except BaseException as error:
                result.update(status="FAILED", scaling_report_error=str(error))
        result["execution_seconds_before_retention"] = time.monotonic() - started
        result["gpu_allocation_scope"] = (
            "Includes benchmark resident preparation, staging, warmup and setup; "
            "not only optimizer time"
        )
        try:
            if workspace.exists():
                write_json(workspace / f"{phase}-execution.json", result)
                available = resources["retained_bytes"] - tree_bytes(retained)
                result["snapshot"] = snapshot(
                    workspace,
                    retained / f"{phase}-snapshot",
                    max_bytes=available,
                    deadline=retention_deadline,
                )
                verify_snapshot(
                    retained / f"{phase}-snapshot",
                    result["snapshot"],
                    deadline=retention_deadline,
                )
                result["artifact_status"] = "VERIFIED"
            else:
                result["artifact_status"] = "NO_WORKSPACE_CREATED"
        except BaseException as error:
            result.update(
                status="FAILED",
                artifact_status="INCOMPLETE",
                artifact_error=f"{type(error).__name__}: {error}",
            )
        result["total_function_seconds"] = time.monotonic() - started
        write_json(retained / f"{phase}-result.json", result)
        commit()
    return {
        key: result[key]
        for key in (
            "status",
            "phase",
            "protocol_sha256",
            "artifact_status",
            "total_function_seconds",
            "actual_billed_cost",
            "storage_recommendation",
            "qualification",
            "gpu_telemetry",
            "cpu_audit_sha256",
            "error",
        )
        if key in result
    }
