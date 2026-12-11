# Issue 33: finish target-hardware qualification

The [offline Modal A100 runner](issue33-modal-a100.md) packages this procedure
for an explicitly user-launched A100 80GB allocation. Preparing its packet does
not allocate hardware. Keep its smoke and sustained dispositions separate.

The existing GPU comparison completed on its earlier Colab workload. Overlapping
repeat ranges meant no separated winner; this is a valid result. This runbook
qualifies the current explicit learner/workload, not every possible production
shape or competitive predictive quality. The agent does not allocate hardware.

## Freeze the candidate before renting a GPU

Use the reviewed commit from PR #357 and record `git rev-parse HEAD`. Keep the
source unchanged throughout preparation, measurement and recovery. Each output
path below must be fresh. Preserve failed attempts instead of overwriting them.
The commands assume the documented project environment is installed and use local
synthetic data only.

Create a finite qualification workload on CPU:

```bash
PYTHONPATH=src python scripts/configure_production_run.py \
  --out qualification.json --device cuda --scale medium \
  --families analytic/linear graph/lin \
  --rows 1024 --features 64 --datasets 8 --batch-datasets 1 \
  --host-memory-gib 64 --storage-gib 20 --seconds 3600
```

This is a small example for checking the packet, not an approved production mix.
Choose the actual family/shape schedule before interpreting throughput. Consult
[family domains](issue33-production-domain-audit.md); do not silently substitute
families which cannot support a requested shape. Keep the resident reference small:
it prepares the entire manifest. Maximum shapes require separate qualification.

Measure the same workload's CPU preparation and archive/compact transport:

```bash
PYTHONPATH=src python scripts/benchmark_prepared_transport.py \
  --config qualification.json --out evidence/transport \
  --storage-bytes 21474836480
```

This retains per-family time, actual stored bytes, source identity and read/decode
trials. Its caches are warm. It does not measure disk reads under GPU contention,
and its inventory has a transport-only learner identity; do not pass it directly
to the training CLI as a learner-bound inventory. Allow disk space for both replay
and compact stores during export, plus evidence and checkpoints.

## User-started A100 measurements

Record the actual GPU name and total memory, CPU allocation, RAM, filesystem and
prices. A100 80GB is the intended target. A successful CPU smoke does not establish
GPU fit. Do not retry failed shapes with hidden downsizing.

First measure learner consumption and simultaneous fresh CPU supply:

```bash
PYTHONPATH=src python scripts/supply_benchmark.py \
  --target-run qualification.json --device cuda --seconds 3600 \
  --repetitions 3 --batch-sizes 1 2 4 --min-datasets 8 \
  --out evidence/supply
python scripts/audit_supply_packet.py evidence/supply > evidence/supply-audit.json
```

The 3,600-second limit applies to this command, not the whole qualification.
Installation, transfers and separate experiments also consume time and money.
Minimums are predeclared; an incomplete run does not qualify. The selected batch
is the best measured candidate, not proof of maximum GPU occupancy.

Freeze the selected batch into a new run document before the matched comparison:

```python
import json
from pathlib import Path

run = json.loads(Path("qualification.json").read_text())
supply = json.loads(Path("evidence/supply/report.json").read_text())
assert supply["status"] == "COMPLETED"
batch = supply["selected_batch_size"]
assert len(run["manifest"]["tasks"]) % batch == 0
run["batch_datasets"] = batch
run["training"]["max_steps"] = len(run["manifest"]["tasks"]) // batch
Path("qualification-batched.json").write_text(json.dumps(run, indent=2) + "\n")
```

Do not change tasks, model, seed or schedule between delivery conditions. Run the
matched comparison and its independent raw-event audit:

```bash
PYTHONPATH=src python scripts/delivery_benchmark.py \
  --target-run qualification-batched.json --device cuda \
  --seconds 3600 --repetitions 3 --out evidence/delivery
python scripts/audit_delivery_packet.py evidence/delivery > evidence/delivery-audit.json
```

The comparison charges setup and generation, rotates seven stream/saved/cache
conditions, retains cumulative reuse points and exercises worker-change recovery.
Inspect completed versus missing conditions. Keep a conclusion of “no separated
winner” when ranges overlap. Do not rerun only to obtain a preferred winner.
“Cold” means empty application cache; neither command proves cold-device reads.
A separate host-level cold-read measurement is required if that deployment regime
matters. Do not flush shared host caches without host-owner authorization.

Apply declared prices offline after the raw audit. Follow the
[measured-cost guide](issue33-measured-cost.md) to create `pricing.json` from your
actual allocation quote:

```bash
python scripts/report_delivery_cost.py evidence/delivery \
  --pricing pricing.json --out evidence/delivery-cost.json
```

This reports measured reuse points and equal monetary-budget prefixes, including
startup and generation. It separately charges all attempted runs and packet
retention. It is not a provider invoice or a startup-disk recommendation.

The matched matrix compares full replay archives with stored/deflate compression.
Compact training files and the rolling queue are separate execution paths. Do not
assign the matrix's archive-reader rate to either path. For a selected compact
candidate, prepare a learner-bound inventory on CPU after freezing the batch:

```bash
PYTHONPATH=src python scripts/prepared_training.py prepare qualification-batched.json \
  --inventory evidence/prepared-replay
PYTHONPATH=src python scripts/prepared_training.py compact qualification-batched.json \
  --replay evidence/prepared-replay --inventory evidence/prepared-compact
```

Then, on the user-started target GPU, verify its actual consumption path:

```bash
PYTHONPATH=src python scripts/prepared_training.py train qualification-batched.json \
  --inventory evidence/prepared-compact --out evidence/prepared-training
```

This short finite check may not supply enough post-warmup updates for a throughput
estimate. Keep its insufficient-evidence status; predeclare a suitably longer
finite qualification segment for sustained measurements. For buffered production,
use the [rolling executor procedure](issue33-rolling-supply.md), retaining separate
concurrent writer and learner measurements. Neither path is covered merely by a
successful archive comparison.

Before training, retain the separate read-only
[scheduled identity and split-label audit](issue33-training-readiness-status.md#finite-inventory-audit-before-target-execution).
Its observed class gaps are evidence to assess against the chosen learner
contract, not permission to filter or resample the schedule. Write its report
outside the inventory. The eight-dataset smoke packet is not sustained evidence:
predeclare at least ten complete batches and enough tasks, based on measured
resident consumption, to provide at least sixty measured seconds after two
warmup batches. A fixed guessed count does not guarantee that duration.

## Turn evidence into a finite storage recommendation

Use [the supply planner](issue33-production-supply.md) only after identifying the
finite segment's dataset count and exact shape/family schedule. Retain the source
receipt and derivation for each input:

| Planner input | Required evidence |
| --- | --- |
| Standalone production rate | Target CPU host preparation wall time including validation, serialization and writing; count all attempts, not just successful generation time |
| Learner consumption rate | Completed resident runs at the frozen model, shapes and batch; use a conservative upper consumption estimate |
| Concurrent live production | Completed fresh-supply runs at that CPU allocation, with contention and consumption reconciliation |
| Buffered production | Separate actual rolling writer measurement under reader/learner contention; never substitute the live rate |
| Read/decode capacity | Intended transport and filesystem under contention; warm isolated reads are diagnostics, not a cold-disk guarantee |
| Stored and decoded byte bounds | Largest measured tasks plus explicit unmeasured-tail allowance, metadata, staging and decoded RAM; averages are insufficient |
| Retained run/evidence bytes | Checkpoint copies, atomic staging and accumulating journals, including source retention policy |
| Duration and stall reserve | Declared finite segment and explicit tolerated producer interruption; not an unlimited 100M-task promise |
| Prices and transfer/startup | Actual quoted allocation, incremental CPU, storage and transfer prices, plus measured durations; not a current marketplace guess |

Unknown buffered throughput means choose the upfront scenario for assessment;
it does not mean rolling production is measured to keep up. A finite buffer cannot
solve a permanent deficit for an unspecified duration. The planner reports scenario
estimates, not paid invoices or an automatic training approval.

The final recommendation must state initial datasets and GiB, preparation time,
peak disk and RAM, expected allocation cost, read/supply limits and the supporting
packet identities. Validate the selected prepared/rolling path with the actual
learner before using the recommendation for a longer segment.

## Closure packet

Retain the complete output directories, frozen configuration, source revision,
price inputs, audits, raw timelines, task-ID traces and recovery records. A lone
`report.json` is insufficient to independently audit archives and consumption.
Use the existing delivery transfer/custody workflow for the matched packet and
retain a checksum manifest for other exported evidence. Verify the copied packet.
Do not publish protected data, environment secrets or credentials.

Close #33 only after review, merge to `main`, and a linked measured recommendation
with explicit limits. Family boundary expansion, long-run curriculum scheduling
and competitive model quality remain separate work; they do not require a
statistically separated delivery winner to close this engineering comparison.
