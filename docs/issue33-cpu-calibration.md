# Candidate: CPU-only calibration with bounded activations

**Completed:** the hosted 96-task CPU calibration passed, with all 317 snapshot
files hash-verified locally. The next protocol is the
[parallel A100 scaling guide](issue33-a100-calibration.md).
The instructions below remain the CPU-only reproduction procedure.

The medium A100 smoke passed. Before another GPU benchmark, prepare and audit a
96-dataset workload on CPU. This uses the same four families, 4,096 × 64 tables,
medium learner configuration and batch four. It deliberately extends the finite
schedule from 16 to 96 datasets; it is not a new GPU performance result.

**The local 96-task preparation passed**, including archive reload and request
matching for every task. Inventory audit, compact export, learner-dimension
checks and eight-task rolling startup also passed locally. See the [retained evidence](verification/issue33-bounded-production/README.md).
A local reproduction of the original-law failure stopped at task index 27 on
exponential overflow; the hosted trace does not identify its failed task index.
The first bounded attempt then stopped at task 35: the retained aggregate
estimator requires about 9 GiB against an 8 GiB allowance. The new profile now
explicitly reserves 16 GiB per I2 producer; the original profile retains 8 GiB.
The candidate's 128 GiB host allocation and one producer remain unchanged.
Admission estimates are not measured peak RSS. The full rerun generated all 96
tasks without retry or replacement; this local pass does not qualify hosted
execution or GPU throughput.

This candidate explicitly selects `bounded-activations-v1`. It caps selected
explosive primitives before independent calibration, changing the generation
law while keeping all 96 task positions, seed 33, the four families and table
sizes. The original profile remains available. Read the
[bounded-law definition](issue33-bounded-activation-law.md); this is not an
equivalent numerical optimization or a replacement for the failed original evidence.

The frozen `qualification_stop_after: cpu` setting stops after verified CPU
preparation. **The launcher does not request the A100 phase.** CPU execution,
image building, downloads and retained storage can still incur charges. A later
GPU run requires a fresh reviewed packet; this is not an implicit resume command.

Use the same Ubuntu/WSL terminal for every step. Keep it connected during launch.
Do not launch if the new packet does not print `CPU_PREPARATION_ONLY` in step 4.

## 1. Update and activate

```bash
cd ~/r0-modal
source .venv/bin/activate
git pull --ff-only origin feat/issue-33-task-delivery
export PYTHONPATH="$PWD/src"
git status --short
```

The last command should print nothing. Do not edit the checkout between preparing
and launching the packet. Check PR #357's CI before launching.

## 2. Create the longer CPU candidate

```bash
export R0_PREVIOUS="$HOME/r0-modal-runs/medium-smoke-20261211T173336Z"
export R0_RUN="$HOME/r0-modal-runs/medium-cpu-bounded-calibration-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R0_RUN"
python scripts/configure_production_run.py \
  --out "$R0_RUN/run.json" \
  --families analytic/linear graph/lin graph/motif graph/source-i2 \
  --production-profile bounded-activations-v1 --seed 33 \
  --scale medium --rows 4096 --features 64 \
  --datasets 96 --batch-datasets 4 \
  --task regression --device cuda --seconds 1800 \
  --host-memory-gib 128 --storage-gib 8
```

`--device cuda` describes the eventual learner configuration; the stop setting
below prevents GPU execution for this calibration. No learning happens in CPU
preparation.

## 3. Freeze CPU-only execution and resource allowances

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["R0_RUN"])
previous = Path(os.environ["R0_PREVIOUS"])
run = json.loads((root / "run.json").read_text())
assert run["production_profile"] == "bounded-activations-v1"
run["qualification_stop_after"] = "cpu"
run["rolling"] = {
    "startup_datasets": 8,
    "dataset_bytes_upper": 256 * 2**20,
    "metadata_bytes": 2**20,
}
resources = json.loads((previous / "resources.json").read_text())
resources.update(
    mode="smoke", cpu_seconds=7200, gpu_seconds=7200,
    step_seconds=3600, benchmark_seconds=120,
    artifact_sync_seconds=600, minimum_datasets=96,
    max_estimated_cost=15,
)
prices = json.loads((previous / "pricing.json").read_text())
for name, data in (("run", run), ("resources", resources), ("pricing", prices)):
    (root / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
print("CPU-only candidate:", root)
PY
```

The unused `gpu_seconds` field remains for the shared resource schema; it does
not authorize or trigger a GPU call with the CPU-only stop setting. The estimate
excludes GPU allocation and retains CPU/startup/artifact/build/storage/transfer
allowances. Review the copied pricing assumptions against your account. The $15
limit gates an estimate; it is not a provider billing cap or automatic cleanup.

## 4. Prepare offline and inspect

```bash
python scripts/prepare_modal_a100.py \
  --config "$R0_RUN/run.json" --resources "$R0_RUN/resources.json" \
  --pricing "$R0_RUN/pricing.json" --out "$R0_RUN/packet"
python - <<'PY'
import json
import os
from pathlib import Path
packet = Path(os.environ["R0_RUN"]) / "packet"
plan = json.loads((packet / "plan.json").read_text())
run = json.loads((packet / "run.json").read_text())
assert run["production_profile"] == "bounded-activations-v1"
print("production_profile:", run["production_profile"])
assert plan["execution_scope"] == "CPU_PREPARATION_ONLY"
for key in ("execution_scope", "source_revision", "datasets", "batch_datasets",
            "estimated_allocation_scenario_cost", "currency"):
    print(f"{key}: {plan[key]}")
PY
```

Expected: `CPU_PREPARATION_ONLY`, 96 datasets and batch four. Review the printed
cost estimate before continuing. This step itself allocates nothing.

## 5. Launch paid CPU preparation only after local verification passes

The full local 96-task validation must pass and the updated source must be
published before using this command. Create a fresh packet; existing packets
retain their original profile and source. Preserve prior run folders and claims.

```bash
python scripts/launch_modal_a100.py \
  --packet "$R0_RUN/packet" --out "$R0_RUN/submission" \
  --volume r0-a100-qualification --execute-paid-run
```

Expected completion:

```text
Execution: COMPLETED; qualification: CPU_PREPARATION_ONLY
```

If it stops with an error, preserve the packet and receipt; do not delete the
claim or retry blindly. This run does not include training or supply comparison.

## 6. Download and verify CPU evidence

```bash
export R0_PROTOCOL="$(python -c 'import json,os; from pathlib import Path; print(json.loads((Path(os.environ["R0_RUN"])/"packet/plan.json").read_text())["protocol_sha256"])')"
export R0_DOWNLOAD="$R0_RUN/download-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R0_DOWNLOAD"
modal volume get r0-a100-qualification "/$R0_PROTOCOL" "$R0_DOWNLOAD"
export R0_RESULTS="$R0_DOWNLOAD/$R0_PROTOCOL"
python - <<'PY'
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, "scripts")
from modal_a100_qualification.supervision import verify_snapshot
root = Path(os.environ["R0_RESULTS"])
report = json.loads((root / "cpu-result.json").read_text())
assert report["status"] == "PREPARED"
assert report["artifact_status"] == "VERIFIED"
verify_snapshot(root / "cpu-snapshot", report["snapshot"],
                deadline=time.monotonic() + 3600)
print("CPU snapshot hashes PASS; GPU was not part of this run")
print("Run folder:", os.environ["R0_RUN"])
PY
```

No `gpu-result.json` is expected. Share the printed run-folder path. Use the
per-family generation and stage timings to review the next complete benchmark
budget, including contention/tail reserve. CPU calibration alone does not measure
CPU/GPU overlap or establish the final startup-dataset/disk recommendation.
