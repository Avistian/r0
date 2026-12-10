"""Wall-time and process-tree memory supervision for the shared training worker."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from r0.modules.cli.lib.training_config import load_training_document


def _memory(pid: int) -> int:
    try:
        pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        return pages * os.sysconf("SC_PAGE_SIZE") + sum(_memory(int(child)) for child in children)
    except (FileNotFoundError, ProcessLookupError):
        return 0


def train_document(path: Path, out: Path, resume: Path | None = None) -> dict[str, Any]:
    _, config = load_training_document(path)
    remaining = config.max_wall_seconds
    if (out / "budget.json").exists():
        previous = json.loads((out / "budget.json").read_text())
        remaining -= previous["seconds"]
        if previous["active_since"] is not None:
            remaining -= max(0, time.time() - previous["active_since"])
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
    with (out / f"worker-{time.time_ns()}.log").open("w") as log:
        process = subprocess.Popen(
            args,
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
        while process.poll() is None:
            peak = max(peak, _memory(process.pid))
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
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
