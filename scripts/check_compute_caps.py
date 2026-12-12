"""scripts/check_compute_caps.py <config.toml>: exit 1 if this run would break a cap (ADR 0004)."""

import csv
import datetime as dt
import hashlib
import os
import pathlib
import subprocess
import sys
import tomllib
from typing import Any

from admission34 import admit

GPU_ORDER = ["none", "T4", "L4", "A10", "A100", "H100"]  # Verify against Modal's GPU docs
if os.environ.get("COMPUTE_ENABLED") != "true":
    sys.exit("Compute caps refuse this run: kill switch")
config = pathlib.Path(sys.argv[1])
raw = config.read_bytes()
cfg = tomllib.loads(raw.decode())
max_runs = int(os.environ.get("MAX_TRAIN_RUNS_PER_DAY", "0"))
max_gpu = os.environ.get("MAX_GPU", "none")
today = dt.datetime.now(dt.UTC).date().isoformat()
ledger = pathlib.Path("results/budget-ledger.csv")
runs_today = 0
if ledger.exists():
    with ledger.open() as f:
        runs_today = sum(
            1
            for r in csv.DictReader(f)
            if r["timestamp_utc"].startswith(today) and r.get("kind") != "fixture"
        )
gpu = cfg.get("compute", {}).get("gpu", "none")
problems: list[str] = []
if runs_today >= max_runs:
    problems.append(f"{runs_today} runs today; cap is {max_runs}")
if GPU_ORDER.index(gpu) > GPU_ORDER.index(max_gpu):
    problems.append(f"config asks for {gpu}; MAX_GPU is {max_gpu}")
for key in ("max_steps", "max_wall_minutes"):
    if key not in cfg.get("training", {}):
        problems.append(f"training.{key} is missing")
if problems:
    print("Compute caps refuse this run:\n  " + "\n  ".join(problems))
    sys.exit(1)
try:
    execution: dict[str, Any] = dict(
        code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config_sha256=hashlib.sha256(raw).hexdigest(),
        gpu=gpu,
        run=os.environ["R0_RUN"],
        max_steps=cfg["training"]["max_steps"],
        max_wall_minutes=cfg["training"]["max_wall_minutes"],
    )
    if any(type(execution[k]) is not int for k in ("max_steps", "max_wall_minutes")):
        raise ValueError("integer limits required")
    history = pathlib.Path(os.environ["R0_RESERVATIONS"])
    if not history.is_absolute() or not history.is_dir():
        raise ValueError("missing durable reservation directory")
    admit(
        pathlib.Path(os.environ["R0_ADMISSION"]),
        history,
        os.environ["R0_RECEIPT_SHA256"],
        os.environ["R0_CANDIDATE"],
        int(os.environ["R0_ATTEMPT"]),
        True,
        execution=execution,
    )
except (ValueError, TypeError, OSError, KeyError) as error:
    sys.exit(f"Compute caps refuse this run: {error}")
print(f"caps ok: {runs_today}/{max_runs} runs today, gpu={gpu} (max {max_gpu})")
