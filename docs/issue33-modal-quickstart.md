# Run r0 on Modal: copy-and-paste walkthrough

Use **Ubuntu/WSL on your PC**, with Git and `uv` installed. These are Bash
commands, not PowerShell or notebook cells. Your PC needs no GPU. Keep the same
terminal open throughout; keep it connected and prevent the PC from sleeping
while the launch command runs. This runner uses an attached Python invocation.

The first run checks the A100 pipeline with eight small datasets. The later
sustained run measures CPU supply alongside GPU training. Neither preset is a
claim that your final model or every 60K × 256 family fits. The runner has passed
local tests. A user-launched run at `cecb4fc4` now reports **COMPLETED / SMOKE_ONLY**:
CPU preparation and A100 replay/compact/rolling training passed. Sustained supply,
disk sizing and independent verification of the full downloaded packet remain
pending. This frozen run predates U5a; see the
[hosted smoke receipt](verification/issue33-modal-source-transport/hosted-smoke.json).

## 1. Get the code and local environment

Create a fresh checkout. If `~/r0-modal` already exists, choose another name;
do not overwrite an existing working tree.

```bash
git clone --branch feat/issue-33-task-delivery --single-branch \
  https://github.com/Avistian/r0.git ~/r0-modal
cd ~/r0-modal
uv sync --frozen --python 3.12
uv pip install --python .venv/bin/python 'modal==1.6.3'
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
git rev-parse HEAD
git status --short
```

Save the printed revision. `git status --short` should print nothing. Do not
pull, edit tracked files, switch commits or run another `uv sync` between packet
preparation and launch. The optional SDK installation does not edit the project
manifest; subsequent environment synchronization may remove it.

If `uv` is missing, install it using the
[official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/)
and reopen the terminal before starting step 1.

## 2. Connect your Modal account

Create/sign into your account at [modal.com](https://modal.com), then run:

```bash
modal setup
```

Complete the browser login; if WSL cannot open the browser, open the printed URL
in your Windows browser. Credentials stay on your machine—do not paste them into
chat. This follows Modal's [setup instructions](https://modal.com/docs/guide/getting-started).

## 3. Create the first smoke configuration

This intentionally tests **1,024 rows × 64 features**, the shared `small` model,
eight regression datasets and two datasets per optimizer update. It exercises
linear, graph-linear, motif and production-I2 sources, then replay, compact and
rolling training on A100. It is not the final workload or an occupancy benchmark.

```bash
export R0_RUN="$HOME/r0-modal-runs/smoke-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$R0_RUN"
python scripts/configure_production_run.py \
  --out "$R0_RUN/run.json" \
  --families analytic/linear graph/lin graph/motif graph/source-i2 \
  --scale small --rows 1024 --features 64 --datasets 8 --batch-datasets 2 \
  --task regression --device cuda --seconds 300 \
  --host-memory-gib 128 --storage-gib 4
```

Create resource and pricing files, and add the rolling buffer settings:

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["R0_RUN"])
run = json.loads((root / "run.json").read_text())
run["rolling"] = {
    "startup_datasets": 4,
    "dataset_bytes_upper": 64 * 2**20,
    "metadata_bytes": 2**20,
}
resources = {
    "mode": "smoke",
    "cpu_cores": 16,
    "memory_mib": 128 * 1024,
    "ephemeral_disk_mib": 512 * 1024,
    "workspace_bytes": 32 * 2**30,
    "retained_bytes": 64 * 2**30,
    "cpu_seconds": 1800,
    "gpu_seconds": 1800,
    "startup_seconds": 300,
    "step_seconds": 600,
    "benchmark_seconds": 120,
    "artifact_sync_seconds": 180,
    "repetitions": 3,
    "minimum_datasets": 8,
    "max_estimated_cost": 15,
}
# Public list-price snapshot checked 2026-12-11. Review against your account.
# Physical cores and RAM are charged for BOTH CPU and GPU allocations.
cpu_hour = (16 * 0.0000131 + 128 * 0.00000222) * 3600
prices = {
    "currency": "USD",
    "rate_source": "https://modal.com/pricing checked 2026-12-11; public list rates",
    "cpu_allocation_cost_per_hour": cpu_hour,
    "gpu_allocation_cost_per_hour": cpu_hour + 0.000747 * 3600,
    "storage_cost_per_gib_hour": 0.09 / (30 * 24),
    "retention_hours": 24,
    "transfer_cost": 64 * 0.04,
    "image_build_cost_allowance": 2,
}
for name, data in (("run", run), ("resources", resources), ("pricing", prices)):
    (root / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
print("Created configuration in", root)
print("CPU allocation USD/hour:", cpu_hour)
print("GPU + CPU + RAM USD/hour:", prices["gpu_allocation_cost_per_hour"])
PY
```

**Review [current Modal prices](https://modal.com/pricing) before continuing.**
The snapshot uses A100 80GB at $0.000747/s, physical CPU cores at
$0.0000131/core/s, and RAM at $0.00000222/GiB/s. It ignores free allowances and
uses a 30-day month for storage conversion. The transfer allowance covers one
full download of the declared retained capacity; adjust it for your actual usage.
Image build gets a $2 planning allowance. These are list-rate assumptions, not an
account-specific quotation or a guarantee of billed cost.

The $15 field is an **offline estimate limit**, not a Modal billing cap. The
smoke scenario computes to about $8.71 with these inputs; actual usage may differ.
Review/edit the three JSON files outside the checkout if your rates or allowance
differ. Do that before the next step. Retained Volume data remains after the run;
the 24-hour price assumption does not automatically delete it.

## 4. Prepare and review the packet — no cloud compute yet

```bash
python scripts/prepare_modal_a100.py \
  --config "$R0_RUN/run.json" \
  --resources "$R0_RUN/resources.json" \
  --pricing "$R0_RUN/pricing.json" \
  --out "$R0_RUN/packet"

python - <<'PY'
import json
import os
from pathlib import Path

p = json.loads((Path(os.environ["R0_RUN"]) / "packet/plan.json").read_text())
for key in ("status", "source_revision", "source_archive", "mode", "gpu", "datasets", "batch_datasets",
            "estimated_allocation_scenario_cost", "currency", "protocol_sha256"):
    print(f"{key}: {p[key]}")
PY
```

Expected: `NOT_RUN`, `smoke`, `A100-80GB`, eight datasets, batch two, and your cost
estimate. This validates the configuration and freezes a local source copy; it
does not generate data, import Modal or allocate hardware. It should print the
packet path, so a silent command is not the expected success signal.

Do not edit files inside `packet/`. A changed configuration needs a new packet
path. Save the `R0_RUN` path printed in step 3 so you can restore it later with
`export R0_RUN="/the/exact/path"`.

## 5. Launch — this starts paid execution

Only run this after reviewing step 4:

```bash
python scripts/launch_modal_a100.py \
  --packet "$R0_RUN/packet" \
  --out "$R0_RUN/submission" \
  --volume r0-a100-qualification \
  --execute-paid-run
```

This is a Python command, not `modal run`. The image build downloads software,
then CPU preparation runs first. If CPU preparation fails, the A100 phase is not
requested. Once preparation verifies, the runner requests one A100 80GB and runs
the three training paths. Build, queue, preparation and logs may take time; the
Modal dashboard shows the app `r0-a100-production-qualification`.

Successful first-run output is:

```text
Execution: COMPLETED; qualification: SMOKE_ONLY
```

That confirms the short pipeline, not sustained GPU supply. If the command
fails, times out or loses connection, **keep the packet and submission folder**
and inspect the Modal app before considering another attempt. Do not rerun this
command blindly or delete `launch-claim.json`: the previous job may have started.
The local `submission/submission.json` records its app ID when one was received.

### Recover from the disk-size registration error

If the exact error says `ephemeral_disk (65536 MiB)` or `262144 MiB` is outside
`[524288, 3145728]`, the old example requested too little container disk.
Modal documents a [512 GiB default and 3 TiB maximum](https://modal.com/docs/guide/resources).
The runner now rejects requests below 512 GiB offline. This changes container
capacity only; the smaller workspace and retained-artifact caps stay unchanged.

This registration error occurred before either phase call, so it did not start
CPU preparation or GPU training. Image building may already have incurred cost.
Preserve the failed packet and claim, and inspect its app before another launch.
For this specific error, update the clean checkout and create a fresh run directory:

```bash
git pull --ff-only origin feat/issue-33-task-delivery
export R0_FAILED="$R0_RUN"
export R0_RUN="${R0_FAILED}-diskfix-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R0_RUN"
cp "$R0_FAILED/run.json" "$R0_FAILED/pricing.json" "$R0_RUN/"
python - <<'PY'
import json
import os
from pathlib import Path

old = Path(os.environ["R0_FAILED"])
new = Path(os.environ["R0_RUN"])
resources = json.loads((old / "resources.json").read_text())
resources["ephemeral_disk_mib"] = 512 * 1024
(new / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
PY
python scripts/prepare_modal_a100.py \
  --config "$R0_RUN/run.json" --resources "$R0_RUN/resources.json" \
  --pricing "$R0_RUN/pricing.json" --out "$R0_RUN/packet"
```

Review the new plan and pricing as in step 4, then use step 5 with the new
`R0_RUN`; it creates a fresh `submission` and protocol identity. Do not edit the
old frozen packet or delete its `launch-claim.json`. The historical offline smoke
receipt remains evidence of its original limited checks, not provider acceptance.

### Recover from `frozen source identity changed`

The first hosted CPU attempt failed this check before workspace creation; no
generation or GPU training ran. The retained receipt omitted the Git status
detail, so the exact remote changed path is unobserved. Local reproduction found
a packaging defect: Modal's directory uploader resolves the tracked
`GLOSSARY.md` symlink into an ordinary file, producing `T GLOSSARY.md` in Git.

The fixed runner uploads a hash-bound `source.tar` instead, preserving Git file
types and executable modes. The image verifies its SHA256 before extraction;
strict source revision and dirty-file checks remain enabled and report expected
and actual revisions plus changed paths on failure. This fix has local packaging
and mocked-provider checks. A subsequent user run reports successful CPU and A100
smoke execution; full downloaded-artifact verification and sustained qualification
remain pending.

Keep the failed packet, submission and app record. After inspecting that attempt,
create a fresh packet from the updated clean checkout:

```bash
git pull --ff-only origin feat/issue-33-task-delivery
export R0_FAILED="$R0_RUN"
export R0_RUN="${R0_FAILED}-sourcefix-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R0_RUN"
cp "$R0_FAILED/run.json" "$R0_FAILED/resources.json" "$R0_FAILED/pricing.json" "$R0_RUN/"
python scripts/prepare_modal_a100.py \
  --config "$R0_RUN/run.json" --resources "$R0_RUN/resources.json" \
  --pricing "$R0_RUN/pricing.json" --out "$R0_RUN/packet"
```

Review the new plan, including `source_archive`, before separately choosing to
run step 5. Do not retry an old packet or remove an old launch claim. CPU startup
and image-build costs from the failed attempt still require billing reconciliation.

## 6. Download the result directory

Run this even after a failed attempt if a retained protocol directory exists:

```bash
export R0_PROTOCOL="$(python -c 'import json,os; from pathlib import Path; print(json.loads((Path(os.environ["R0_RUN"])/"packet/plan.json").read_text())["protocol_sha256"])')"
modal volume ls r0-a100-qualification "/$R0_PROTOCOL"
export R0_DOWNLOAD="$R0_RUN/download-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R0_DOWNLOAD"
modal volume get r0-a100-qualification "/$R0_PROTOCOL" "$R0_DOWNLOAD"
export R0_RESULTS="$R0_DOWNLOAD/$R0_PROTOCOL"
```

Modal's [Volume download command](https://modal.com/docs/cli/latest/volume)
recursively downloads directory contents. Create the destination directory first:
SDK 1.6.3 otherwise treats it as a file. It retains the protocol subdirectory,
so verification uses `R0_RESULTS`. If an earlier attempt left a `results` file,
keep it and use the fresh download directory above.
The folder contains `cpu-result.json`, `gpu-result.json` when available, and
`cpu-snapshot/` and `gpu-snapshot/`. A hard failure may leave only partial progress.

Verify available snapshot hashes locally:

```bash
python - <<'PY'
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts")
from modal_a100_qualification.supervision import verify_snapshot

root = Path(os.environ["R0_RESULTS"])
for phase in ("cpu", "gpu"):
    receipt = root / f"{phase}-result.json"
    if not receipt.exists():
        print(phase, "INCOMPLETE: no final receipt; retain all available files")
        continue
    report = json.loads(receipt.read_text())
    if report.get("artifact_status") != "VERIFIED" or "snapshot" not in report:
        print(phase, "INCOMPLETE:", report.get("artifact_status"))
        continue
    verify_snapshot(root / f"{phase}-snapshot", report["snapshot"],
                    deadline=time.monotonic() + 3600)
    print(phase, "snapshot hashes PASS; execution:", report.get("status"))
PY
```

A hash pass verifies the download, not training acceptance. Preserve partial
results too. If no remote folder exists, retain the local packet and submission
receipt and inspect the app; absence alone is not permission to relaunch.

## 7. Make a ZIP to share

```bash
python - <<'PY'
import os
import shutil
from pathlib import Path

root = Path(os.environ["R0_RUN"])
share = root / "share"
share.mkdir(exist_ok=False)
for name in ("plan.json", "run.json", "resources.json", "pricing.json"):
    shutil.copy2(root / "packet" / name, share / name)
for name in ("submission", "results"):
    if (root / name).exists():
        shutil.copytree(root / name, share / name)
archive = shutil.make_archive(str(root / "r0-modal-report"), "zip", share)
print("Share this ZIP:", archive)
PY
explorer.exe "$(wslpath -w "$R0_RUN")"
```

The final command opens the folder in Windows Explorer. On ordinary Linux, open
that folder with your file manager instead. Attach **`r0-modal-report.zip`** here;
sending its Windows path alone does not upload it. This packages the snapshots
and receipts without copying your Modal credentials or virtual environment.
For a large sustained inventory the ZIP can be large: keep the complete local
copy and provide a downloadable link if attachment limits prevent upload.

## 8. After smoke passes: prepare the sustained benchmark candidate

**Send the smoke ZIP first if you want help choosing the next run.** The
following larger example is offline-valid, but not timed on A100. Check the smoke
preparation/step timings before spending on it: every supply condition warms up
through the manifest, so an oversized schedule can consume the benchmark budget
before measurement. A smaller schedule may instead train for less than 60 seconds.

Use the same checkout/environment. This example tests a declared four-family
candidate at **4,096 × 64**, the `medium` shared model, 256 datasets and batch four.
It is a throughput experiment, not final model selection or the 60K × 256 envelope.
Its benchmark compares resident supply, fresh CPU production, delivery modes and
three prepared/rolling training paths. The current fresh-production matrix uses
1/2/4 workers; rolling uses one producer even though 16 CPU cores are allocated.

```bash
export R0_SMOKE="$R0_RUN"
export R0_RUN="$HOME/r0-modal-runs/sustained-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$R0_RUN"
python scripts/configure_production_run.py \
  --out "$R0_RUN/run.json" \
  --families analytic/linear graph/lin graph/motif graph/source-i2 \
  --scale medium --rows 4096 --features 64 --datasets 256 --batch-datasets 4 \
  --task regression --device cuda --seconds 1800 \
  --host-memory-gib 128 --storage-gib 32

python - <<'PY'
import json
import os
from pathlib import Path

root, smoke = Path(os.environ["R0_RUN"]), Path(os.environ["R0_SMOKE"])
run = json.loads((root / "run.json").read_text())
run["rolling"] = {
    "startup_datasets": 16,
    "dataset_bytes_upper": 256 * 2**20,
    "metadata_bytes": 2**20,
}
resources = json.loads((smoke / "resources.json").read_text())
resources.update(
    mode="sustained", ephemeral_disk_mib=512 * 1024,
    workspace_bytes=128 * 2**30, retained_bytes=256 * 2**30,
    cpu_seconds=7200, gpu_seconds=21600, step_seconds=5400,
    benchmark_seconds=3600, artifact_sync_seconds=600,
    minimum_datasets=256, max_estimated_cost=75,
)
prices = json.loads((smoke / "pricing.json").read_text())
# Recheck prices before use; 256 GiB is this candidate's retained-capacity bound.
prices["transfer_cost"] = 256 * 0.04
for name, data in (("run", run), ("resources", resources), ("pricing", prices)):
    (root / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
print("Sustained candidate:", root)
PY
```

Review its rates, larger time/storage allowances and estimate, and size its
schedule from the first measurements before repeating **steps 4–7**. The $75 limit is again an estimate gate, not a hard bill cap.
The benchmark needs three repeats; each measured prepared path needs at least
8 updates and 60 seconds after two warmup updates. The fixed candidate may still
finish too quickly or exhaust a bound. `INSUFFICIENT_EVIDENCE` means retain this
attempt and choose a new explicit schedule based on its timing; it is not a pass.

For the eventual **60,000 × 256** workload, author a separate configuration with
`--rows 60000 --features 256`, your actual model scale, supported families and
explicit batch. First test that exact shape/model in smoke mode. Large-shape
family admission and GPU fit are unproven; do not silently shrink them and call
that production qualification. The supported envelope is not a promise that
every family supports its largest corner. Official native TabICLv2 is also not
currently selectable through this production-manifest runner.

## What to send back / what we can conclude

Send the ZIP (including unsuccessful attempts). For sustained runs the useful
files include `gpu-snapshot/supply/report.json`, `delivery/report.json`,
`train-*/prepared-supply.json`, `gpu-samples.csv`, both phase results and the
inventory/dimension audits. Inspect benchmark verdicts, not just `COMPLETED`.

With matched target measurements we can calculate initial dataset count,
initial/peak disk GiB, CPU preparation time and allocation cost using the
[supply planner](issue33-production-supply.md). This runner does not automatically
turn a successful short run into a storage recommendation or maximum GPU usage.
Keep downloaded evidence; remove remote inventory only after you no longer need
it for recovery or analysis, and account for continued Volume storage meanwhile.

The [full runner guide](issue33-modal-a100.md) explains protocol identity,
resource limits, uncertain outcomes and retained evidence in more detail.

Offline guide verification: every Bash block passed syntax checking; both copied
configuration commands and JSON-generation blocks executed locally and passed
the real public constructors and packet admission. The example estimates were
$8.7067056 (smoke) and $44.924556 (sustained). No Modal import, authentication,
software installation, dataset generation or cloud execution was used in that check.
