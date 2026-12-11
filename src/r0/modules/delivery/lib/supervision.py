"""Bound the entire worker lifetime, including imports and failed attempts."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.report import read_events, summarize_case, write_json
from r0.modules.training import memory_bytes


def disk_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # Atomic completion and LRU eviction can remove a sampled entry.
            continue
    return total


def resource_failure_reason(error_type: str, message: str) -> str | None:
    """Normalize worker allocator/OS failures even if RSS polling misses the peak."""
    lower = message.lower()
    if error_type == "OutOfMemoryError" or "cuda out of memory" in lower:
        return "gpu-memory limit"
    if error_type == "MemoryError" or any(
        text in lower
        for text in (
            "host-memory budget exhausted",
            "defaultcpuallocator",
            "cannot allocate memory",
            "can't allocate memory",
        )
    ):
        return "host-memory limit"
    if "no space left on device" in lower or "disk quota exceeded" in lower:
        return "storage limit"
    return None


def supervised(
    document: dict[str, Any],
    out: Path,
    *,
    seconds: float,
    memory_gib: float,
    storage_bytes: int,
    root: Path,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "input.json", document)
    started, peak, storage_peak = time.monotonic(), 0, disk_bytes(root)
    case_storage_peak = disk_bytes(out)
    reason = None
    with (out / "worker.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "r0.modules.delivery.lib.worker",
                str(out / "input.json"),
                str(out),
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            },
        )
        try:
            while process.poll() is None:
                peak = max(peak, memory_bytes())
                case_storage_peak = max(case_storage_peak, disk_bytes(out))
                storage_peak = max(storage_peak, disk_bytes(root))
                if time.monotonic() - started >= seconds:
                    reason = "wall-time limit"
                elif peak > memory_gib * 2**30:
                    reason = "host-memory limit"
                elif storage_peak > storage_bytes:
                    reason = "storage limit"
                if reason:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    break
                time.sleep(0.1)
        except Exception as error:
            reason = f"monitor failure: {error}"
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    # Capture retained checkpoints even if the worker exits between polls.
    case_storage_peak = max(case_storage_peak, disk_bytes(out))
    storage_peak = max(storage_peak, disk_bytes(root))
    if storage_peak > storage_bytes and reason is None:
        reason = "storage limit"
    elapsed = time.monotonic() - started
    if elapsed >= seconds and reason is None:
        reason = "wall-time limit"
    failures = [
        e
        for name in ("events.jsonl", "supply-events.jsonl")
        for e in read_events(out / name)
        if e["event"] == "case_failure"
    ]
    failure_path = out / "worker-failure.json"
    if failure_path.exists():
        failures.append(json.loads(failure_path.read_text()))
    for failure in failures:
        classified = resource_failure_reason(
            failure.get("error_type", ""), failure.get("error", "")
        )
        if classified is not None:
            reason = classified
    result: dict[str, Any] = {
        "reserved_seconds": seconds,
        "returncode": process.returncode,
        "reason": reason,
        "seconds": elapsed,
        "started_monotonic": started,
        "peak_host_bytes": peak,
        "peak_storage_bytes": storage_peak,
        "peak_case_storage_bytes": case_storage_peak,
        "status": "COMPLETED" if process.returncode == 0 and reason is None else "INCOMPLETE",
        "monitor_interval_seconds": 0.1,
    }
    if document.get("action") == "case":
        report = summarize_case(out)
        report["peak_case_storage_bytes"] = case_storage_peak
        report["case_storage_scope"] = (
            "Sampled case directory, including tasks, checkpoints and worker evidence; "
            "0.1-second polling plus final read. Transient peaks and supervisor output "
            "written after measurement are excluded."
        )
        events = read_events(out / "events.jsonl")
        starts = [e for e in events if e["event"] == "case_started"]
        overhead = starts[0]["monotonic"] - started if starts else elapsed
        report["worker_startup_seconds"] = overhead
        report["seconds"] = elapsed
        report["targets_per_allocation_minute"] = 60 * report["consumed_targets"] / elapsed
        for point in report["matched_workload"].values():
            point["seconds"] += overhead
            point["seconds_per_target"] = point["seconds"] / point["targets"]
        report["status"] = report["status"] if result["status"] == "COMPLETED" else "INCOMPLETE"
        write_json(out / "report.json", report)
        result["report"] = report
    write_json(out / "supervision.json", result)
    return result
