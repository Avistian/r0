"""Wall-time and process-tree memory supervision for the shared training worker."""

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, TextIO, cast

from r0.modules.cli.lib.training_config import load_training_document
from r0.modules.training import ExecutionBudget, memory_bytes, write_training_report


def train_document(
    path: Path, out: Path, resume: Path | None = None, *, progress: TextIO | None = None
) -> dict[str, Any]:
    _, config = load_training_document(path)
    previous: dict[str, Any] | None = None
    remaining = config.max_wall_seconds
    if (out / "budget.json").exists():
        previous = cast(dict[str, Any], json.loads((out / "budget.json").read_text()))
        remaining -= previous["seconds"]
        if previous["active_since"] is not None:
            remaining -= previous["reserved_seconds"]
    spent_before = config.max_wall_seconds - remaining
    if remaining <= 0:
        raise ValueError("wall-time budget exhausted; no automatic extension")
    out.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "-m",
        "r0.modules.cli.lib.training_worker",
        str(path.resolve()),
        str(out.resolve()),
    ]
    if resume is not None:
        args.append(str(resume.resolve()))
    previous_report_time = (
        (out / "report.json").stat().st_mtime_ns if (out / "report.json").exists() else -1
    )
    started, peak, reason = time.monotonic(), 0, None
    monitor_error: str | None = None
    requested_stop = False
    ledger: dict[str, Any] | None = None
    missing_since: float | None = None
    budget_read_misses = 0
    worker_id = uuid.uuid4().hex
    log_path = out / f"worker-{time.time_ns()}.log"
    with log_path.open("w") as log, log_path.open("rb") as reader:

        def forward() -> None:
            if progress is None:
                return
            while True:
                offset = reader.tell()
                line = reader.readline()
                if not line.endswith(b"\n"):
                    reader.seek(offset)
                    return
                if line.startswith(b"train step="):
                    with suppress(OSError):
                        print(line.decode(errors="replace"), end="", file=progress, flush=True)

        process = subprocess.Popen(
            args,
            stdout=log,
            stderr=log,
            start_new_session=True,
            env={
                **os.environ,
                "R0_TRAIN_WORKER_ID": worker_id,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            },
        )
        try:
            while process.poll() is None:
                forward()
                peak = max(peak, memory_bytes(process.pid))
                if (
                    not requested_stop
                    and (out / f".worker-ready-{process.pid}").exists()
                    and time.monotonic() - started >= remaining - min(10, remaining * 0.1)
                ):
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGUSR1)
                    requested_stop = True
                try:
                    observed = json.loads((out / "budget.json").read_text())
                except FileNotFoundError:
                    # Mounted storage may briefly hide a file during replacement.
                    # Keep the last observed lease; never reset or extend its deadline.
                    budget_read_misses += 1
                    if ledger is not None or (out / f".worker-ready-{process.pid}").exists():
                        if missing_since is None:
                            missing_since = time.monotonic()
                        if time.monotonic() - missing_since >= 5.0:
                            reason = "budget ledger unavailable"
                else:
                    ledger, missing_since = observed, None
                if (
                    ledger is not None
                    and ledger.get("owner_token") == worker_id
                    and ledger["active_since"] is not None
                    and time.time() > ledger["active_since"] + ledger["reserved_seconds"]
                ):
                    reason = "budget heartbeat lease expired"
                if time.monotonic() - started >= remaining:
                    reason = "wall-time budget exhausted"
                elif peak > config.max_memory_gib * 2**30:
                    reason = "host-memory budget exhausted"
                if reason:
                    break
                time.sleep(0.05)
        except Exception as error:
            # This boundary owns the worker and must retain monitoring failures.
            monitor_error = f"{type(error).__name__}: {error}"
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            forward()
    report_path = out / "report.json"
    report: dict[str, Any] = {}
    fresh_report = False
    report_error: str | None = None
    try:
        value = json.loads(report_path.read_text())
        if not isinstance(value, dict):
            raise ValueError("worker report must be an object")
        report = cast(dict[str, Any], value)
        fresh_report = report_path.stat().st_mtime_ns != previous_report_time
    except (OSError, ValueError) as error:
        report, report_error = {}, f"{type(error).__name__}: {error}"
    if (
        reason
        or monitor_error
        or report_error
        or not report
        or process.returncode not in (0, 1)
        or not fresh_report
        or (process.returncode != 0 and report.get("status") == "PASS")
    ):
        report.update(
            status="INCOMPLETE" if reason else "FAIL",
            reason=reason
            or monitor_error
            or report_error
            or "worker failed; inspect retained worker log",
        )
    report["supervision"] = {
        "seconds": time.monotonic() - started,
        "peak_process_tree_bytes": peak,
        "returncode": process.returncode,
        "budget_read_misses": budget_read_misses,
    }
    if monitor_error:
        report["supervision"]["monitor_error"] = monitor_error
    if report_error:
        report["supervision"]["report_error"] = report_error
    try:
        budget = ExecutionBudget(
            out / "budget.json",
            max_steps=config.max_steps,
            max_seconds=config.max_wall_seconds,
            memory_gib=config.max_memory_gib,
            require_existing=True,
        )
        current = budget.read()
        expected = (report.get("budget") if fresh_report else None) or previous or ledger
        if expected is None:
            if current["owner_token"] != worker_id:
                raise ValueError("cannot identify budget owned by worker")
            expected = current
        budget.settle_supervision(
            minimum_seconds=spent_before + report["supervision"]["seconds"],
            peak_memory=peak,
            identity=expected["identity"],
        )
        report["budget"] = budget.read()
        report["supervision"]["accounting_status"] = "SETTLED"
    except Exception as error:
        # Never turn a worker PASS into a claim of completed supervisor accounting.
        report["supervision"]["accounting_status"] = "UNRESOLVED"
        report["supervision"]["accounting_error"] = f"{type(error).__name__}: {error}"
        if "budget" in report:
            report["worker_budget_snapshot"] = report.pop("budget")
        if report.get("status") == "PASS":
            report.update(status="FAIL", reason=f"budget settlement failed: {error}")
    write_training_report(out, report)
    return report
