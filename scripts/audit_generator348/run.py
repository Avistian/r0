"""Execute a frozen local audit with per-process-group wall watchdogs."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main():
    out = Path(sys.argv[1])
    manifest = json.loads((out / "manifest.json").read_text())
    records = out / "jobs.jsonl"
    if records.exists():
        raise ValueError("Never overwrite/retry an existing audit; choose a fresh run")
    start = time.monotonic()
    for job in manifest["jobs"]:
        folder = out / "jobs" / job["id"]
        if time.monotonic() - start >= manifest["limits"]["whole_run_seconds"]:
            status = "NOT_RUN_TOTAL_TIME_CAP"
            elapsed = 0
        elif (
            sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            >= manifest["limits"]["output_admission_bytes"]
        ):
            status = "NOT_RUN_OUTPUT_CAP"
            elapsed = 0
        else:
            begin = time.monotonic()
            with (
                (folder / "stdout.txt").open("w") as stdout,
                (folder / "stderr.txt").open("w") as stderr,
            ):
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "scripts/audit_generator348/worker.py",
                        str(folder / "job.json"),
                        str(folder),
                    ],
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    },
                )
                try:
                    code = process.wait(timeout=manifest["limits"]["job_wall_seconds"])
                    status = "FINISHED" if code == 0 else f"PROCESS_EXIT_{code}"
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    status = "WALL_TIMEOUT"
            elapsed = time.monotonic() - begin
        record = dict(job=job["id"], family=job["family"], status=status, process_seconds=elapsed)
        with records.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
