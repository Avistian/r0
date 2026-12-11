# Sustained candidate: blocked pending benchmark budgeting repair

**Do not launch the historical candidate below.** Offline packet admission checks
configuration structure; it does not establish that the experiment can finish.
The smoke runs succeeded. This block concerns the sustained benchmark schedule,
not a failure of the medium smoke run.

## Evidence and budget mismatch

The medium smoke at `6a1b8156` used 4,096 rows × 64 features, the medium model,
batch four and 16 datasets. CPU preparation and all three training paths passed.
Both downloaded snapshots were hash-verified: 77 CPU files and 123 GPU files.
The [retained summary](verification/issue33-modal-source-transport/medium-smoke.json)
binds receipt hashes and the measured source/protocol.

| Path | Measured datasets | Measured updates | Measured seconds |
| --- | ---: | ---: | ---: |
| Replay | 8 | 2 | 35.526 |
| Compact | 8 | 2 | 6.849 |
| Rolling | 8 | 2 | 6.893 |

Rolling separately recorded eight produced datasets and 110.472 generation
seconds. Its initial inventory and warmup can hide a supply deficit in the short
measurement. These windows differ: do not treat their ratio as a qualified
steady-state deficit or derive a disk recommendation from it.

The current supply runner regenerates its resident pool inside each resident
attempt, warms up through at least one full manifest, and completes full workload
cycles during measurement. Each pilot receives at most
`3 * (10 + 10) + 60 = 120` seconds; ordinary cases with the default 60-second
measurement receive at most `3 * (10 + 60) + 60 = 270` seconds, subject to the
remaining global allowance. Increasing the outer Modal timeout does not remove
these inner limits. A 256-dataset candidate with these slow generators has a
material risk of spending its allowance on setup or warmup before measurement.
This is a code/timing-based budget diagnosis, not an observed sustained-run failure.

Source: `supply_experiment.py` reserves per-attempt time; `supply_source.py`
builds the resident pool; `supply_run.py` imposes full-manifest warmup and cycle
completion. All are under `src/r0/modules/delivery/lib/`.

## Repair status

The [explicit-budget repair](issue33-explicit-benchmark-budgets.md) now reserves
every attempt and stage, validates the complete schedule offline, and prevents
shortened attempts from stealing later reservations. No workload or threshold
was reduced. The historical preset below is still blocked: it has neither the
new budget declarations nor a reviewed complete-matrix timing/cost estimate.

The 96-dataset bounded hosted CPU calibration passed. The next protocol is
[parallel rolling A100 scaling](issue33-a100-calibration.md) using the exact
manifest and 1/2/4/8/16 producers, before budgeting the complete matrix.
This separate scaling protocol does not silently omit conditions from that matrix.

## Before the next paid GPU launch

1. Use the explicit-budget runner and declare setup, warmup, measurement and
   teardown allowances together. Charge all generation/replay costs and retain
   failed attempts and original bounds.
2. Preserve declared task identities, family/shape coverage, batching and equal
   update schedules for delivery isolation. Declare any distinct native-stream
   workload separately. Do not silently drop slow families or shorten a cohort.
3. Freeze a new plan at the already smoke-tested medium model, 4,096 × 64 and
   batch four. Size prepared-path counts from observed timings with reserve;
   require at least eight measured updates and sixty seconds. Budget the entire
   three-repeat supply/delivery matrix, not just one condition.
4. Review the revised resource/cost estimate and publish replacement launch
   instructions. Then the user may launch a fresh packet; do not reuse old claims.
5. Verify the resulting timelines, task traces, restart/worker-count recovery and
   cold/warm scope. Calculate initial datasets, initial/peak GiB, preparation time,
   reuse break-even and allocation cost before proposing closure of #33.

**The runtime repair does not approve the historical preset.** Until replacement
sizing is reviewed, preserve the successful smoke evidence and do not launch it.

## Historical candidate — reference only, not launch instructions

The following previously published example is retained for traceability. Its
configuration was offline-valid; its budget was not qualified by a sustained run.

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

