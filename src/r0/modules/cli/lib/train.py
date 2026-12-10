"""Wall-time and process-tree memory supervision for the shared training worker."""

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from r0.modules.cli.lib.training_config import load_training_document
from r0.modules.training import ExecutionBudget, memory_bytes, write_training_report


def train_document(path: Path, out: Path, resume: Path | None = None) -> dict[str, Any]:
    _, config = load_training_document(path)
    remaining = config.max_wall_seconds
    if (out / "budget.json").exists():
        previous = json.loads((out / "budget.json").read_text())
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
    requested_stop = False
    worker_id = uuid.uuid4().hex
    with (out / f"worker-{time.time_ns()}.log").open("w") as log:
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
        while process.poll() is None:
            peak = max(peak, memory_bytes(process.pid))
            if (
                not requested_stop
                and (out / f".worker-ready-{process.pid}").exists()
                and time.monotonic() - started >= remaining - min(10, remaining * 0.1)
            ):
                os.killpg(process.pid, signal.SIGUSR1)
                requested_stop = True
            if (out / "budget.json").exists():
                ledger = json.loads((out / "budget.json").read_text())
                if (
                    ledger.get("owner_token") == worker_id
                    and ledger["active_since"] is not None
                    and time.time() > ledger["active_since"] + ledger["reserved_seconds"]
                ):
                    reason = "budget heartbeat lease expired"
            if time.monotonic() - started >= remaining:
                reason = "wall-time budget exhausted"
            elif peak > config.max_memory_gib * 2**30:
                reason = "host-memory budget exhausted"
            if reason:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                break
            time.sleep(0.05)
    report_path = out / "report.json"
    report: dict[str, Any] = json.loads(report_path.read_text()) if report_path.exists() else {}
    if (
        reason
        or not report
        or process.returncode not in (0, 1)
        or report_path.stat().st_mtime_ns == previous_report_time
        or (process.returncode != 0 and report.get("status") == "PASS")
    ):
        report.update(
            status="INCOMPLETE" if reason else "FAIL",
            reason=reason or "worker failed; inspect retained worker log",
        )
    report["supervision"] = {
        "seconds": time.monotonic() - started,
        "peak_process_tree_bytes": peak,
        "returncode": process.returncode,
    }
    if report.get("budget") and report_path.stat().st_mtime_ns != previous_report_time:
        budget = ExecutionBudget(
            out / "budget.json",
            max_steps=config.max_steps,
            max_seconds=config.max_wall_seconds,
            memory_gib=config.max_memory_gib,
        )
        budget.settle_supervision(
            minimum_seconds=spent_before + report["supervision"]["seconds"],
            peak_memory=peak,
            identity=report["budget"]["identity"],
        )
        report["budget"] = budget.read()
    write_training_report(out, report)
    return report
