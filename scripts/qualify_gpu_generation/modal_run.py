"""One explicitly authorized bounded Modal qualification; never a training adapter."""

import io
import json
import os
import tarfile
from pathlib import Path

import modal

PAYLOAD = Path(os.environ.get("R0_QUALIFICATION_PAYLOAD", "/opt/r0"))
SOURCE = os.environ["R0_QUALIFICATION_SOURCE"]
app = modal.App("r0-bounded-gpu-qualification")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy==2.5.5", "torch==2.15.0")
    .uv_pip_install("scikit-learn==1.9.1")
    .env(
        {
            "PYTHONPATH": "/opt/r0/src",
            "R0_QUALIFICATION_SOURCE": SOURCE,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    .add_local_dir(PAYLOAD, remote_path="/opt/r0", ignore=["**/__pycache__/**"])
)


@app.function(
    image=image,
    gpu="T4",
    cpu=(2, 2),
    memory=(4096, 4096),
    timeout=300,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def qualify():
    import hashlib
    import subprocess
    import sys
    import time

    out = Path("/tmp/r0-gpu-qualification")
    started = time.monotonic()
    run = subprocess.run(
        [
            sys.executable,
            "/opt/r0/scripts/qualify_gpu_generation/run.py",
            "--device",
            "cuda",
            "--out",
            str(out),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=260,
    )
    files = sorted(p for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in files)
    if size > 32_000_000:
        raise ValueError("qualification evidence exceeds bounded32MB return payload")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(out)), recursive=False)
    raw = buffer.getvalue()
    return {
        "returncode": run.returncode,
        "log": run.stdout,
        "seconds": time.monotonic() - started,
        "source": SOURCE,
        "archive_bytes": raw,
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "raw_bytes": size,
        "actual_cost_usd": "NOT_MEASURED",
    }


@app.local_entrypoint()
def main(out: str):
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=False)
    claim = {
        "status": "SUBMITTING",
        "source": SOURCE,
        "app_id": app.app_id,
        "gpu": "T4",
        "max_containers": 1,
        "timeout_seconds": 300,
        "retries": 0,
        "actual_cost_usd": "NOT_MEASURED",
    }
    path = destination / "submission.json"
    path.write_text(json.dumps(claim, indent=2) + "\n")
    try:
        result = qualify.remote()
    except BaseException as error:
        claim.update(status="FAILED_OR_UNCERTAIN", error=f"{type(error).__name__}: {error}")
        path.write_text(json.dumps(claim, indent=2) + "\n")
        raise
    (destination / "gpu-evidence.tar.gz").write_bytes(result.pop("archive_bytes"))
    (destination / "remote.log").write_text(result.pop("log"))
    claim.update(result, status="COMPLETE" if result["returncode"] == 0 else "FAILED")
    path.write_text(json.dumps(claim, indent=2) + "\n")
    if result["returncode"]:
        raise SystemExit(result["returncode"])
