# Prepare data before allocating the training GPU

For the complete target run sequence, see [A100 qualification](issue33-a100-qualification.md).

The candidate target is an A100 80GB-class GPU, with an overall envelope of
60,000 total rows, 256 features and 100 classes. This is **not yet target-hardware
qualification**. Shape, family, model, batch and delivery settings must be measured
together. The existing small Colab benchmark is not a qualification of these maxima.

## Decide how much to prepare

Run `PYTHONPATH=src python scripts/plan_production_supply.py scenario.json --out plan.json`.
The scenario contains `rates` and `budget`, matching the public
`ProductionSupplyRates` and `ProductionSupplyBudget` dataclasses. All prices are
caller inputs in one currency; no current provider price is assumed.

For example (illustrative rates and prices, not A100 measurements):

```json
{
  "rates": {
    "workload_identity": "replace-with-exact-model-shapes-families-batch-and-source",
    "standalone_datasets_per_second": 8,
    "concurrent_datasets_per_second": 6,
    "buffered_datasets_per_second": 6,
    "learner_datasets_per_second": 10,
    "read_datasets_per_second": 20,
    "dataset_bytes_upper": 67108864
  },
  "budget": {
    "datasets": 1000,
    "batch_datasets": 1,
    "prefetch_batches": 2,
    "stall_seconds": 10,
    "storage_bytes": 42949672960,
    "memory_buffer_bytes": 1073741824,
    "cpu_preparation_cost_per_hour": 1,
    "concurrent_cpu_cost_per_hour": 1,
    "gpu_allocation_cost_per_hour": 4,
    "storage_cost_per_gib_hour": 0
  }
}
```

This scenario needs a 501-dataset head start for 100 seconds of training: 400
cover the sustained deficit, 100 cover the declared stall reserve, and one covers
batch-start timing. Preparation takes 62.625 seconds at the supplied standalone rate. Increasing prefetch alone
cannot cover an indefinitely slower producer. Full upfront preparation needs
1,000 datasets and exceeds this example's storage budget.

The planner compares live, buffered and upfront scenarios. It accounts for
preparation, concurrent CPU work, GPU allocation including startup, disk retention
and transfer. Storage uses conservative peak occupancy throughout retention.
GPU price should include the whole rented machine; set incremental concurrent CPU
cost to zero if already included. Set transfer time/cost and startup time explicitly
for your setup. Estimates exclude unknown failures/retries and are `SCENARIO_ONLY`.

Measure live and buffered production separately: buffered production includes
serialization/writes while the learner reads. Reading rate includes decoding.
Use conservative rates over the actual shape/family schedule, not an average of
unrelated family rates. The stored byte bound must cover the largest task's file, metadata and staging.
Set `decoded_dataset_bytes_upper` separately from measured host representations;
if omitted, the stored bound must conservatively cover memory too. RAM for generator
workspace, model, interpreter and OS is additional. Include retained checkpoint
copies and checkpoint staging in `retained_run_bytes`, and accumulating per-task
journals in `evidence_bytes_per_dataset`. These contribute to disk capacity and
storage cost even for live generation. Their default zero values mean no allowance
has been included; they are not measurements that evidence is free. Averages plus a finite reserve
are a planning assumption, not a guarantee against arbitrary stalls.

## Separate the CPU and GPU stages

The public delivery API provides `prepare_inventory` and `open_prepared_inventory`.
Preparation saves a finite manifest through the existing verified archive format.
It preserves task identities, checks retained tasks against their requests and
publishes a completion receipt only after all tasks succeed. Resume reuses those
exact archives; failed draws are never replaced. Consumption verifies file hashes,
manifest/source/model identities and refuses a missing archive rather than
starting generation. Bounded reading overlaps training. Dataset batches are
acknowledged only after a successful optimizer update and retain a resume cursor.

The executable interface is:

```bash
# Run on a CPU-only allocation, before renting the GPU.
PYTHONPATH=src python scripts/prepared_training.py prepare run.json --inventory /data/segment

# Transfer the complete inventory, including receipts, then run on the target machine.
PYTHONPATH=src python scripts/prepared_training.py train run.json --inventory /data/segment --out /data/run
```

`run.json` contains `manifest` (the public `Manifest.document()`), `training`
(the `TrainingConfig` dataclass as a JSON object, including its `model`),
`batch_datasets`, `prefetch_batches` and `storage_bytes`. Its task count must equal
`max_steps * batch_datasets`. The script binds the complete training configuration
and a hash of the Python runtime source, so changing either requires a newly
bound preparation. `--resume /data/run/checkpoints` resumes training with the same
configuration and inventory. Keep the inventory immutable during consumption.

Use a separate CPU allocation: turning CUDA off on a rented GPU instance does
not stop GPU billing. Prepare finite segments rather than storing 100M datasets
by default. The upfront command executes fully prepared finite segments. A separate rolling
executor now overlaps production and training with checkpoint-gated reclamation;
see [rolling delivery](issue33-rolling-supply.md). Its actual concurrent production
rate must be measured before using a buffered scenario.

## Candidate learner and family settings

`LearnerConfig.a100()` declares 48K context + 12K query rows, 256 features and
100 classes. `execution_profile="a100-v1"` uses scaled dot-product attention,
requires Flash Attention on CUDA, recomputes attention-block activations during
backpropagation and uses BF16 autocast in the trainer with FP32 weights. Small
CPU output/gradient comparisons use the existing reference implementation.
The scaled path chunks embeddings and whole attention blocks before Q/K/V and
feed-forward allocation, recomputes each chunk, and keeps activation addends in
the BF16 activation dtype. `attention_chunk_tokens` bounds independent sequence
chunks and receiver slices; a complete key sequence still must fit. This does not
bound total saved block inputs, output concatenations or the whole model.

Profiles are `LearnerConfig.a100(scale="pilot"|"small"|"medium"|"target")`:
443,479 / 7,030,775 / 27,783,031 / 53,028,727 parameters respectively. The medium
candidate uses 12 ICL blocks at cell width 128; it is not an exact reproduction of
the report's 26.4M model. The default remains the small pilot.
The CUDA kernel, peak memory, batch size, throughput and GPU occupancy still
require execution on the actual target. Start with one large dataset per batch;
choose larger batches only from measured throughput/memory headroom. There is
no universal batch of 256 large datasets.

`LinearRecipe(version="linear-production-v1")` explicitly permits 60K rows;
the old linear version retains its 20K ceiling. This new version changes the
addressed random streams and is recorded in task provenance.
`production_family_components()` preserves every catalog family and exposes its
adaptations: larger explicit construction/record budgets, plus bounded integer
width/depth and bounded log-uniform scale for the previously unbounded network
hyperprior. These are engineering distributions, not P1 paper parity. They remain
editable. Exact-GP and fitted-family limits still apply; this catalog does not
establish every family at 60K×256 or eliminate all possible numerical failures.

## Remaining qualification

Before a long paid run, verify the exact family/shape schedule, archive throughput,
model memory and steady-state training together on the target host. Retain the
per-family generation times, inventory size, consumer waits, GPU memory peaks,
throughput and total allocation time. A successful preparation means that finite
inventory is ready; a successful CPU comparison does not establish GPU readiness.
All-family boundary-domain qualification, measured host RAM requirements and
target-hardware batch qualification remain outstanding. The rolling executor has
local recovery checks; its sustained target-host throughput remains unmeasured. Until those
are implemented and measured, this is a candidate setup rather than a declaration
that real production training is qualified.

## Measure the selected workload

The supply benchmark now accepts the same explicit manifest and learner settings.
Use a small representative qualification manifest, not the entire long-run
inventory: the resident reference prepares the whole manifest before measurement.
The builder defaults to 64 datasets; qualify maximum shapes with a smaller complete
batch-aligned manifest first (for example, eight datasets):

```bash
PYTHONPATH=src python scripts/supply_benchmark.py --device cuda --seconds 3600 \
  --target-run run.json --batch-sizes 1 2 4 --min-datasets 8 --out /data/supply-pilot
```

This is a user-started GPU benchmark, not a CPU preparation command. Its allocation
allowance includes generation/setup. It records the actual configuration, manifest,
minimum sample count and tested batches. Choose the dataset minimum before the run;
changing it changes the evidence rule. Three repeats, 60 measured seconds and eight
updates per repeat remain required for a supply verdict. Unfinished runs retain
`INSUFFICIENT_EVIDENCE`; a time allowance cannot guarantee completion of large tasks.
The selected batch is the fastest measured resident candidate, not proof of global
maximum GPU utilization. Host memory uses the explicit training configuration and
GPU allocation remains capped at 75% of device memory.

CPU preparation writes `inventory.json` with total archive bytes and a per-family
table of counts, stored bytes, largest archive, generation time and number newly
generated in that attempt. Reusing an inventory does not masquerade as fresh
production throughput. Generation timings exclude serialization; total preparation
wall time includes validation, writes and receipt hashing. Preserve `events.jsonl`
for the separate stages and failed attempts.

The training command writes `prepared-supply.json` alongside its training report.
It excludes the first two acknowledged updates, then records actual datasets/s,
query targets/s and the fraction of wall time spent waiting for prepared input.
Wait includes archive decoding, episode conversion and hashing. It includes gaps
between measured updates; the remaining wall time must not be called GPU busy
time. Startup/verification and teardown are excluded from this steady interval
and remain allocation costs. Keep at least eight measured updates over 60 seconds,
and repeat on the actual disk/host before using these figures for planning.

Use these measurements to replace the scenario inputs. Record the intended run
length, actual family/shape mix and prices with the resulting plan. Disk reading
must keep up as well as generation; additional files on disk cannot repair a slow
reader. A rolling plan is conditional on a bounded producer/reclamation service;
use the separate rolling command for that execution mode and measure its
checkpoint and producer overhead on the intended host.

## Compact training inventory

Full replay archives include mechanism and diagnostic provenance. Export exact
training episodes into a separate directory before transferring to the GPU:

```bash
PYTHONPATH=src python scripts/prepared_training.py compact run.json \
  --replay /data/replay-segment --inventory /data/training-segment
PYTHONPATH=src python scripts/prepared_training.py train run.json \
  --inventory /data/training-segment --out /data/run
```

The training command detects the inventory format. Compact files preserve
float64 values, missing cells, categories, schema, targets, row order and
identities; they do not contain generator mechanisms. Original archives remain
on CPU storage for replay. The completion receipt binds each compact file to its
original archive hash and binds the complete source/manifest/learner identity.
Only the compact directory must be transferred for training. Hash verification
runs before learner construction and again on each file read. No pickle or
silent generation fallback is used.

The compact export cap includes staging and receipts. Both inventories coexist
during export: budget their **combined** disk occupancy on the CPU host.
Consumption evidence is stored separately under the training output's `supply`
directory and needs additional run-storage capacity. Direct API callers default
to a sibling `<inventory>-consumption` directory. Consuming data leaves the compact
inventory unchanged. Per-task `compact_read` events report bytes, hashing time,
decoding time and worker CPU time; summed worker times are not elapsed throughput.
Compact delivery events do not claim a fresh full-task content hash: their
`content` field is null and the read event records the verified compact-file hash.

Measure the intended manifest before choosing a storage format:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_prepared_transport.py --config run.json \
  --out /data/transport-comparison --storage-bytes 1073741824
```

This CPU-only command retains generation times, archive and compact bytes per
family, startup verification time, and three alternating-order read trials.
Without `--config`, it uses the small eight-stratum engineering workload.
The OS cache is warm; this does not establish cold disk throughput, GPU supply,
or all-family performance. Simple numeric tasks can have slightly larger compact
files, whereas provenance-heavy tasks can shrink substantially. Choose from
measurements rather than assuming a universal compression ratio. The reader still
materializes validated Python episodes; large-table preprocessing and host RAM
remain targets for further measurement.


## Build a finite candidate configuration

```bash
PYTHONPATH=src python scripts/configure_production_run.py --out run.json \
  --scale medium --families analytic/linear graph/lin \
  --rows 1024 --features 64 --datasets 64 --batch-datasets 1 \
  --host-memory-gib 64 --storage-gib 20
```

This writes a configuration without generating data or allocating a GPU. Set host
memory and storage to actual available allowances. The two-family example is a
qualification workload, not the intended all-family training mixture. All catalog
names remain selectable, but unsupported shape/family combinations remain explicit
errors; consult the [domain audit](issue33-production-domain-audit.md). Use
`--rows 60000 --features 256 --datasets 8 --batch-datasets 1` for an explicitly
supported large-shape family and qualify that workload separately. Small curriculum
buckets and maximum-shape memory checks serve different purposes.

For rolling execution, add a `rolling` object to the JSON with measured
`dataset_bytes_upper`, planned `startup_datasets`, and `metadata_bytes`. The first
bound includes encoded-file staging, not host RAM. Then run:

```bash
PYTHONPATH=src python scripts/prepared_training.py rolling-prepare run.json --inventory /data/queue
PYTHONPATH=src python scripts/prepared_training.py rolling-train run.json \
  --inventory /data/queue --out /data/run
```

Preparation occurs on CPU before renting the GPU. Training verifies startup files
without generating them. Resume requires the retained checkpoint directory via
`--resume`; pressure checkpoints publish model/optimizer/source state before
reclaiming consumed data. The queue's external evidence journal and learner
checkpoints need additional disk capacity. Frequent pressure checkpoints can
reduce throughput, so measure their cost and enlarge retention capacity if needed.
