# A100 80GB: compare 1, 2, 4, 8 and 16 CPU producers

**Local verification passed; check GitHub CI before launching.** This replaces the withdrawn
single-producer candidate, whose estimates could not represent a parallel setup.

The hosted bounded CPU run passed all 96 datasets and five CPU stages. Its 317
snapshot files passed hash verification. The [receipt summary](verification/issue33-bounded-production/hosted-cpu.json)
records 23.1 minutes of CPU stages, 586 MiB replay and 229 MiB compact data.

This new protocol keeps those exact task identities: four families, seed 33,
4,096 × 64 tables, the medium shared model and batches of four. It uses actual
persistent CPU producer processes in the rolling training pipeline, with one
numerical-library thread per producer. It does not merely multiply a one-worker rate.

| Condition | Repeats | Purpose |
| --- | ---: | --- |
| Replay | 1 | Diagnostic cost of training from replay archives |
| Prepared compact data | 3 | GPU consumption reference without live generation |
| Rolling with 1 / 2 / 4 / 8 / 16 producers | 3 each | Measured CPU production, input wait and GPU throughput under concurrent training |

Batch four is frozen to isolate worker scaling. GPU batch-size, final model and
large-shape tuning still need their own measurements; this is not the fastest
possible GPU configuration by assumption.

The 18 comparison cases rotate their order. Each has 24 total updates: two
warmup and 22 measured updates / 88 datasets. Every rolling case starts with the
same eight task positions already prepared. Cases have separate inventories,
checkpoints and receipts. Short cases below 60 measured seconds remain
`INSUFFICIENT_EVIDENCE`; no automatic workload extension or seed replacement occurs.

**Successful execution reports `ROLLING_SCALING_ONLY`.** This is a declared
finite scaling experiment, not the existing full supply/delivery matrix, final
60K × 256 qualification, or proof of maximum GPU occupancy. The report retains
worker timings and the same measurement windows as GPU consumption so prefetched
input and summed worker time cannot be mistaken for sustained production rate.

The candidate requests **16 physical CPU cores, 320 GiB host RAM and A100 80GB**.
Memory is conservatively reserved at 17 GiB per producer, 272 GiB aggregate,
plus 48 GiB for the learner and other processes. These are construction/encoding
allowances, not observed RAM consumption. Local checks measured 1.78 GiB serial
peak RSS and 5.36 GiB combined RSS with four producers on this exact cohort;
16-worker memory is not yet measured. Sixteen workers on the former 128 GiB
host would not fit these declared reservations. Once actual memory and throughput
are measured, the selected production setup can be sized more closely.

## 1. Update to the tested parallel-production branch

Run every step in the same Ubuntu/WSL terminal. Keep it connected during launch.

```bash
cd ~/r0-modal
source .venv/bin/activate
git status --short
git fetch origin
git switch feat/issue33-parallel-rolling
git pull --ff-only origin feat/issue33-parallel-rolling
export PYTHONPATH="$PWD/src"
git log -1 --oneline
```

The status command should print nothing; preserve any local edits before switching.
Use the parallel-production branch above; merged PR #357 alone lacks this worker
sweep. Check GitHub CI for this branch before launching.

## 2. Create a fresh GPU candidate from the successful CPU configuration

This copies configuration, not old receipts or launch claims. It preserves the
exact manifest. The runner prepares fresh CPU artifacts for the new protocol;
it does not attach an A100 to the earlier CPU-only run or reuse its Volume path.

```bash
export R0_PREVIOUS="$HOME/r0-modal-runs/medium-cpu-bounded-calibration-20261211T191121Z"
export R0_RUN="$HOME/r0-modal-runs/a100-rolling-scaling-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R0_RUN"
python - <<'PY'
import json
import os
from pathlib import Path

previous = Path(os.environ["R0_PREVIOUS"])
root = Path(os.environ["R0_RUN"])
run = json.loads((previous / "run.json").read_text())
assert run["production_profile"] == "bounded-activations-v1"
assert run["batch_datasets"] == 4
assert run["training"]["max_steps"] == 24
assert run["training"]["device"] == "cuda"
run["qualification_stop_after"] = "gpu"
run["training"]["max_wall_seconds"] = 1800
run["training"]["max_memory_gib"] = 320
run["storage_bytes"] = 4 * 2**30
run["rolling_scaling"] = {
    "version": "rolling-scaling-v1", "workers": [1, 2, 4, 8, 16], "repetitions": 3,
    "producer_memory_bytes": 17 * 2**30,
    "producer_memory_budget_bytes": 272 * 2**30,
    "host_headroom_bytes": 48 * 2**30,
    "evidence_reserve_bytes": 16 * 2**30,
    "budgets": {
        "cpu_steps": {"prepare-replay": 1800, "audit-inventory": 600,
                      "check-dimensions": 180, "export-compact": 720},
        "prefill_seconds": 600, "step_overhead_seconds": 30,
        "phase_overhead_seconds": 180,
    },
}
resources = json.loads((previous / "resources.json").read_text())
resources.update(
    mode="smoke", cpu_cores=16, memory_mib=320 * 1024,
    ephemeral_disk_mib=512 * 1024, workspace_bytes=128 * 2**30,
    retained_bytes=256 * 2**30, cpu_seconds=14400, gpu_seconds=36000,
    step_seconds=2400, max_estimated_cost=100,
)
prices = {
    "currency": "USD",
    "rate_source": "https://modal.com/pricing checked 2026-12-11; list rates; no credits assumed",
    "cpu_allocation_cost_per_hour": (16 * 0.0000131 + 320 * 0.00000222) * 3600,
    "gpu_allocation_cost_per_hour": (16 * 0.0000131 + 320 * 0.00000222 + 0.000747) * 3600,
    "storage_cost_per_gib_hour": 0.09 / (30 * 24),
    "retention_hours": 24, "transfer_cost": 256 * 0.04,
    "image_build_cost_allowance": 2,
}
for name, data in (("run", run), ("resources", resources), ("pricing", prices)):
    (root / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
assert run["manifest"] == json.loads((previous / "run.json").read_text())["manifest"]
print("Fresh candidate:", root)
print("Manifest unchanged; GPU phase enabled")
PY
```

The limits reserve the complete schedule: four hours CPU and ten hours GPU,
plus startup/artifact retention. These are allowance ceilings, not predicted
runtime. They include fresh CPU preparation and all 19 GPU cases, even if a
case fails; unused allowance is not asserted as billed usage. The complete stage
schedule must fit before launch. The GPU stays allocated during each case's
CPU decoding, worker startup, checkpoints and teardown.

The list-rate allocation scenario is approximately **$88.60**, with a **$100
estimate gate**. Step 3 prints the exact calculation. Rates come from
[Modal pricing](https://modal.com/pricing); CPU/RAM limits were checked against
[resource documentation](https://modal.com/docs/guide/resources). Recheck your
account before launching. The estimate assumes 24-hour retention at the full
256 GiB bound and full-bound download charges, without free credits. It is not a
measured bill or provider-enforced spending cap. Retained storage can keep costing
money after compute stops.

## 3. Prepare the packet offline and inspect it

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
assert run["qualification_stop_after"] == "gpu"
assert run["production_profile"] == "bounded-activations-v1"
assert run["rolling_scaling"]["workers"] == [1, 2, 4, 8, 16]
assert plan["mode"] == "smoke"
assert plan["qualification_protocol"] == "ROLLING_SCALING_ONLY"
assert plan["datasets"] == 96 and plan["batch_datasets"] == 4
assert plan["execution_scope"] != "CPU_PREPARATION_ONLY"
for key in ("qualification_protocol", "mode", "execution_scope", "source_revision", "datasets", "batch_datasets",
            "estimated_allocation_scenario_cost", "currency"):
    print(f"{key}: {plan[key]}")
PY
```

This step allocates nothing. Check the printed cost and source before continuing.
Do not edit source/configuration after freezing the packet. If preparation fails,
keep its error; do not launch or reuse a previous packet.

## 4. Launch the paid CPU + A100 run

```bash
python scripts/launch_modal_a100.py \
  --packet "$R0_RUN/packet" --out "$R0_RUN/submission" \
  --volume r0-a100-qualification --execute-paid-run
```

Expected final result: `COMPLETED` with qualification `ROLLING_SCALING_ONLY`. CPU preparation
must pass before A100 is requested. If execution succeeds but a comparison has
less than 60 measured seconds, the launcher may report `INCOMPLETE`; that means
the measurement is too short, not that its files should be discarded. An error is not permission to retry the same
claim: preserve the packet/submission and download available evidence first.

## 5. Download into a new directory and verify both snapshots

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
for phase, expected in (("cpu", "PREPARED"), ("gpu", "COMPLETED")):
    path = root / f"{phase}-result.json"
    if not path.exists():
        raise SystemExit(f"{phase}: no final receipt; retain files and share the run folder")
    report = json.loads(path.read_text())
    assert report["status"] == expected, report.get("error", report["status"])
    assert report["artifact_status"] == "VERIFIED"
    verify_snapshot(root / f"{phase}-snapshot", report["snapshot"],
                    deadline=time.monotonic() + 3600)
    print(phase, "execution and snapshot hashes PASS")
gpu = json.loads((root / "gpu-result.json").read_text())
qualification = gpu["qualification"]
assert qualification["status"] == "ROLLING_SCALING_ONLY"
print("Evidence:", qualification["evidence_status"])
for case in qualification["cases"]:
    supply = case.get("supply", {})
    print(case["name"], case["training"], case["evidence"],
          "tables/s:", supply.get("datasets_per_second"),
          "input-wait fraction:", supply.get("data_wait_fraction"))
print("Share this run folder:", os.environ["R0_RUN"])
PY
```

## 6. Share the folder and retain the evidence

Send the printed `R0_RUN` path. Keep the CPU-only calibration folder too.
We will compare each worker count against the compact reference across three
repeats, inspecting measured consumption, production during the same interval,
input wait, actual worker overlap, memory and disk peaks. The report keeps CPU
prefill separate from GPU-phase production and retains short/failed cases.

Choose the best measured configuration by throughput and allocation cost, not by
assuming 16 workers must win. Then calculate a finite prefill requirement from the
matched supply deficit, the intended training duration, dataset sizes and an
explicit margin. Validate the selected buffer in a longer run before calling it
a production recommendation. This 96-task experiment can exhaust its finite
producer cohort, so it alone is not evidence of indefinite steady-state supply.

Issue #33 stays open for the full comparison/recovery evidence and measured disk
recommendation. Keep the historical 256-dataset sustained preset withdrawn.

## Optional ready-first batching

The default rolling policy is `"ordered"`. Set `run["rolling"]["batching"] = "ready-first"`
before freezing a fresh packet to let the learner take the earliest available
manifest indices whenever a full batch is ready. This needs concurrent producers
to help with slow draws. An explicit CPU startup prefill still prepares its fixed
prefix. No running or previously frozen job changes policy.

With eight datasets per batch, if dataset 16 is slow, batch two can contain
9–15 and 17. Dataset 16 takes priority over later indices once ready. The last
batch can still wait for it. A completed schedule contains every request once.
Earlier batches can favor fast families, and the changed batch order can change
the optimizer trajectory. Compare learning quality separately.

The source saves the chosen indices before returning a batch. The ledger
`rolling.json` holds the zero-based order, including any selection ahead of the
last checkpoint. The learner checkpoint binds its acknowledged prefix by hash.
Restoring against the same inventory replays already selected batches, even if
more files are now ready. Reclamation follows the checkpointed indices, so a
skipped low index survives. Keep the ledger, retained files and checkpoint
together. A fresh run may select a different order. Failed or interrupted draws
remain terminal. Each replayed optimizer update still counts against the execution budget. Allow space for the index list in both ledger copies.

### Compare ordered and ready-first on the same draws

For a paired experiment, apply these changes in step 2 before writing the config.

```python
run["rolling"].pop("batching", None)
run["rolling_scaling"]["workers"] = [8, 16]
run["rolling_scaling"]["compare_batching"] = True
```

Update the worker assertion in step 3 to match. Verify that the plan includes
16 cases, with three repeats of each policy at each worker count, three compact
references and a replay diagnostic. The two policies alternate which runs first
across repeats. Each case has a separate inventory. Admission reserves all CPU
prefills, GPU stages and storage before launch. The five-count sweep paired at
every count exceeds the original workspace and phase budgets.

Inspect `rolling-scaling-report.json`. Compare each worker count and repeat
using `supply.datasets_per_second`, `supply.data_wait_fraction`, and
`batch_metrics`. The latter reports median sampled GPU utilization during the
measured window, projected GPU allocation cost per million datasets, changed
batches and the largest per-family count difference from the ordered prefix at
any batch boundary. Missing GPU samples give a null median. The cost projection
excludes setup, prefill, storage and transfer. Retain the short-case evidence
gate. Check `supply.delivery_order` against the manifest and group by batch size
to recover the exact acknowledged batches.
