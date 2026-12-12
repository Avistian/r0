# User-started Modal A100 qualification

For the copy-and-paste Windows/WSL walkthrough, start with the
[Modal quickstart](issue33-modal-quickstart.md). This page is the detailed
protocol and resource reference.

This runner prepares a reviewable packet offline, prepares synthetic inventory on
CPU, then requests one **A100 80GB** only after that preparation verifies. Hosted
execution now has a user-run **COMPLETED / SMOKE_ONLY** receipt at `cecb4fc4`:
CPU preparation and all three A100 training transports passed. Remote artifacts
were subsequently hash-verified locally. A medium smoke at `6a1b8156` also passed
with U5a; its 77 CPU and 123 GPU snapshot files were verified. Sustained supply
and storage sizing remain pending. Agents must not
run the launch command or access credentials.
The runner is an additional user entrypoint; it does not change the guarded
agent-training workflow or authorize an agent to allocate hardware.

**The historical sustained preset remains blocked** pending reviewed sizing.
The [explicit-budget repair](issue33-explicit-benchmark-budgets.md) is implemented;
see the [historical diagnosis](issue33-sustained-candidate-blocked.md).
The resource example below is a reference, not a launch-ready recommendation.
The [next CPU-only calibration](issue33-cpu-calibration.md) freezes
`qualification_stop_after: cpu`, stops after verified preparation and excludes
GPU allocation from its scenario estimate. Absence of that field defaults to
the full pipeline; unknown values fail admission. A future GPU run needs a fresh
packet. CPU execution, build, retention and downloads still incur costs.

## Freeze the actual workload

Supply the reviewed `run.json` accepted by `scripts/prepared_training.py`, including
the exact manifest, CUDA `TrainingConfig`, `LearnerConfig` with `a100-v1`, optimizer
batch, prefetch and storage cap. The existing
`scripts/configure_production_run.py` can author candidate manifests. It does not
approve the production mixture or establish GPU fit. Keep each family's
[supported domain](issue33-production-domain-audit.md); the overall envelope is
60,000 rows, 256 features and 100 classes, not every family's Cartesian domain.
This runner never replaces a family, shrinks a shape, changes the model, reduces
the batch or retries a failed task to obtain a successful result.

Add explicit rolling settings to the supplied run document:

```json
{
  "rolling": {
    "startup_datasets": 32,
    "dataset_bytes_upper": 67108864,
    "metadata_bytes": 1048576
  }
}
```

These are **format examples, not measured recommendations**. Choose complete
batches, a per-task byte bound covering compact encoding/staging, and a startup
candidate that fits the declared cap. A first qualification cannot already know
the target production and consumption rates. Its storage recommendation remains
`NOT_MEASURED`. After measurements, use the
[existing supply planner](issue33-production-supply.md) with explicitly sourced
rates, byte tails, duration, stall reserve and caller prices. Do not infer a
100M-task disk requirement from a tiny packet, average bytes or a faster CPU-only
generator timer.

Prepared replay, compact and rolling training use the **exact finite supplied
optimizer schedule**. The supply benchmark instead uses its manifest as a
shape/family template: it assigns fresh task IDs, applies its documented benchmark
step/time bounds, and reuses a resident reference pool. The delivery matrix also
measures declared reuse passes. These existing benchmark semantics are retained,
not relabeled as the single finite prepared schedule. The supplied model, shapes
and selected batch remain fixed. A batch sweep requires separate explicit
candidate plans; this runner does not select or rewrite a batch behind the user.

## Declare allocation and retention budgets

Create `resources.json`. This example is a candidate envelope, not a quotation or
an assertion that the workload fits:

```json
{
  "mode": "sustained",
  "cpu_cores": 16,
  "memory_mib": 131072,
  "ephemeral_disk_mib": 524288,
  "workspace_bytes": 214748364800,
  "retained_bytes": 429496729600,
  "cpu_seconds": 7200,
  "gpu_seconds": 21600,
  "startup_seconds": 300,
  "step_seconds": 7200,
  "benchmark_seconds": 3600,
  "artifact_sync_seconds": 600,
  "repetitions": 3,
  "minimum_datasets": 256,
  "max_estimated_cost": 100
}
```

Set `max_estimated_cost` to your own allowance in the pricing file's currency.
Both CPU and GPU functions use the declared physical CPU allocation and host RAM
as request/limit pairs. The GPU function requests exactly `A100-80GB`, with no GPU
fallback. Each function has one container, no warm pool, zero function retries and
single-use containers. The actual GPU must report A100, at least 75 GiB usable
device memory and BF16 support. Actual CPU model/count/affinity, available cgroup
CPU/RAM limits, Python/Torch/CUDA identity and sampled GPU driver/UUID information
are retained. Unavailable metadata is `UNKNOWN`.

CPU allocation is not producer count. The current fresh-supply matrix tests one,
two and four workers, subject to its CPU/memory admission checks; the rolling
path uses one producer. The example's 16 allocated CPU cores do not request 16
producers. This protocol measures those existing paths and does not establish
use of every allocated core or maximum GPU utilization. Changing producer counts
requires a separate implementation and an explicitly frozen comparison.

The workspace cap covers replay, compact, rolling, checkpoints, logs and benchmark
packets. Keep additional headroom beyond three inventory caps. The retained cap
covers the immutable CPU snapshot and final/failed GPU snapshot. File sizes are
supervised and copy bytes checked while writing; short polling overshoots are
possible. Modal's requested ephemeral capacity is not claimed to be a smaller
hard per-run filesystem quota. Snapshot copies and verification require enough
time and space; partial evidence is reported as incomplete.

Ten seconds of each phase allowance is reserved for command cleanup. The
retention allowance includes a fifteen-second final receipt/commit margin.
These do not expand the provider function deadline. Every command runs under an
owned Linux subreaper. After the command exits, the supervisor reaps already
exited children and allows up to 0.5 seconds for helpers in the same process
group, including Python’s multiprocessing resource tracker, to exit. Live
detached descendants get no grace period. A surviving process triggers cleanup
and exit 125 even if the command itself succeeded.

Create `pricing.json` from your actual allocation quote. Replace every `null`:

```json
{
  "currency": "USD",
  "rate_source": "Your dated allocation quote or invoice reference",
  "cpu_allocation_cost_per_hour": null,
  "gpu_allocation_cost_per_hour": null,
  "storage_cost_per_gib_hour": null,
  "retention_hours": null,
  "transfer_cost": null,
  "image_build_cost_allowance": null
}
```

Allocation rates cover the whole requested host; do not double-charge included
CPU as incremental GPU cost. The plan charges declared startup, phase and retention
allowances, retained capacity, transfer and an explicit image-build allowance.
It is a scenario check against your allowance, **not a hard provider billing cap**.
Image build, scheduling, billing rounding, external retention and uncertain
outcomes require invoice reconciliation. Keep provider account spending controls.
Container idle/scaledown billing is not bounded by this scenario calculation;
single-use containers and zero warm containers are requested, but no zero-idle
billing guarantee is assumed. Include any quoted idle allowance in your budget
headroom and reconcile both CPU and GPU allocations against provider billing.
No current marketplace rate is invented or fetched by this runner.

API compatibility was also checked without importing the SDK against cached
Modal 1.6.3 source: `App.function` accepts the selected resource, timeout,
serialization and single-use options; `Volume.from_name` accepts version 2;
`Image.add_local_dir` accepts `copy=True` and explicit ignore patterns. This
earlier signature check did not establish preservation of tracked symlinks. The
reviewed files had these SHA256 hashes:

| Cached file | SHA256 |
| --- | --- |
| `modal/app.py` | `12339baf9710796915a973bff2bbb704ef9db98849f52298d563c02dc0f4ce9f` |
| `modal/_image.py` | `e5a6296966a885eb962094fd45b88884012c18a62d8f0379d71c6a2be33245ce` |
| `modal/volume.py` | `c1b4d512b888bf77638de500b945a42c00601b8a696cd3265cb25e5746debf74` |
| `modal-1.6.3.dist-info/METADATA` | `3ff41159714509006f8f5f591bbeae80eb94f85235361edf439dff755db24364` |

This is static signature evidence. A subsequent user attempt built an image and
entered the CPU function but failed its source check. The revised archive
transport has local roundtrip evidence and a subsequent user-run
[successful hosted smoke receipt](verification/issue33-modal-source-transport/hosted-smoke.json).
Downloaded snapshots subsequently passed local hash verification. Sustained
A100 qualification remains pending.

## Prepare the offline packet

From a clean, committed checkout with the documented r0 environment:

```bash
PYTHONPATH=src python scripts/prepare_modal_a100.py \
  --config /tmp/run.json --resources /tmp/resources.json --pricing /tmp/pricing.json \
  --out /tmp/r0-a100-packet
```

Use a fresh destination outside the checkout. This performs public configuration
admission and makes a local shallow Git copy so existing benchmarks retain the
real source revision. It seals that copy into `source.tar`, binding the archive
size/SHA256 into the plan. The image verifies and extracts this single file,
preserving tracked symlinks and executable modes with container-local ownership.
Unsafe external symlinks and hardlinks are rejected. Directory upload is not used:
its symlink dereferencing reproduces the earlier source-check rejection locally.
The exact remote dirty entry was not retained; `T GLOSSARY.md` was reproduced
locally from the uploader's documented-in-source resolution behavior.
It does not import Modal, install packages, download data,
generate datasets or allocate a GPU. Review the copied documents and `plan.json`.
Changing them invalidates the packet. Tracked environment files are rejected.
Keep the input JSON files outside the clean checkout. The packet also binds the
image package declaration and runner policy. Launch must use the same source
revision with no dirty runtime files; it rejects a newer or modified launcher
before importing the SDK. Prepare a new reviewed packet for a changed candidate.

`smoke` is a distinct mode in `resources.json`: it runs the three actual prepared
paths but skips the sustained supply/delivery matrix. Supply an explicitly short
finite schedule if desired; the runner never changes its shapes or count. Smoke
always reports `SMOKE_ONLY`, even if it happens to run for a long time.

Sustained mode requires exactly three repeats, batch size at most 256, and
versioned [attempt and stage budgets](issue33-explicit-benchmark-budgets.md).
Complete benchmark totals may exceed 3,600 seconds only within the explicitly
admitted stage/phase/cost limits and the 24-hour function boundary. Its prepared paths
need at least ten supplied batches and **at least eight measured updates and sixty
measured seconds after two warmup updates**. A fixed guessed count does not
guarantee that duration. Supply warmup covers the full manifest and measurements
complete workload cycles, so a large template can exhaust its predeclared budget.
Do not silently shorten the workload or rerun only a preferred condition.

## User launch only

The user must already have the optional Modal SDK and their own authenticated
environment. No SDK installation or credential access is performed by the agent.
The following command is paid execution and must be run only by the user:

```bash
PYTHONPATH=src python scripts/launch_modal_a100.py \
  --packet /tmp/r0-a100-packet --out /tmp/r0-a100-submission \
  --volume r0-a100-qualification --execute-paid-run
```

The user invocation builds a Python 3.12 image with Git and explicitly pinned
NumPy, CUDA-capable PyTorch, SciPy, scikit-learn, xgboost-cpu and wandb packages.
This downloads software during the user's image build, not datasets or model
weights. The actual image ID and package declaration are retained. The source
copy includes its `.git` directory; automatic unrelated source inclusion is
disabled. Image construction and serialized Volume capture follow the documented
SDK interfaces. A user-run smoke receipt confirms the revised path completed;
each new frozen workload still requires its own qualification.

CPU preparation creates learner-bound replay archives, runs identity/label and
actual dimension audits, exports compact training files and prepares rolling
startup inventory. A failed CPU phase prevents the GPU call. Observed class gaps
remain in the audit; tasks are not filtered or resampled. The GPU phase copies the
verified CPU snapshot to the same local ephemeral path, preserving rolling
filesystem custody, then runs the existing measurement and training commands.
Rolling work executes on local storage with advisory-lock/fsync/rename semantics;
the Volume is used for retained snapshots, not claimed to be the rolling filesystem.

Runner v6 validates each request independently on the CPU host. The launcher
passes the SHA-256 digest of that audit directly to the GPU function. Replay
checks the staged audit, ordered request keys, source and learner identities,
inventory receipt, archive bytes and decoded task and episode IDs. Reconstructing
a graph recipe on another host can change floating-point matrix entries even
when the archive is unchanged. The replay diagnostic therefore reads the exact
audited episodes. Standalone replay without the CPU digest still reconstructs
and compares each request. Never derive a trusted digest from an unverified
download. Use a fresh packet for this runner version.

CPU pre-preparation does **not** eliminate every GPU setup cost. The existing
resident/supply and delivery benchmarks prepare their own reference pools. That
work, staging, imports, warmup, checkpointing and evidence retention remain charged
to the allocation. `nvidia-smi` samples device utilization/memory once per second
after hardware validation through staging/setup/training. Missing or invalid
samples yield `UNKNOWN`; learner wall time is not GPU busy time or occupancy.

The launch prints execution and qualification separately. Sustained prepared
paths that finish too quickly produce `INCOMPLETE / INSUFFICIENT_EVIDENCE` and a
nonzero launch exit. A successful execution does not imply supply keeps up,
maximum GPU utilization, a disk recommendation or competitive learning quality.
Inspect the existing supply verdicts, delivery audits, prepared wait measurements,
raw telemetry and intended production transport together.

## Keep and inspect every attempt

The packet's exclusive launch claim is fsynced before any provider operation.
Each remote phase also commits a unique started claim before work. There is no
automatic retry or resubmission after a lost acknowledgement. Do not delete these
claims to retry an uncertain run; inspect its app and retained evidence first.
Reusing the same protocol identity in the same Volume fails safely against the
existing phase claim, even from a second local packet copy. No force/retry option
is provided.

The named Volume retains `<protocol_sha256>/cpu-result.json`, `gpu-result.json`,
progress receipts and checksum-bound `cpu-snapshot/` and `gpu-snapshot/` trees.
The snapshots include raw benchmark packets, audits, logs, inventory receipts,
checkpoints, rolling journals and telemetry. The local `submission.json` binds
the app/image/Volume and reports exceptions or uncertain outcomes. Download the
complete protocol directory through the user's Modal Volume tools and verify its
snapshot hashes; a lone summary JSON is insufficient.

An OOM, host failure or provider hard timeout can prevent final Python cleanup
and final Volume commit. In that case the last committed `STARTED`/progress record
is the available evidence and the outcome is **UNKNOWN**, not a guaranteed final
failure packet or permission to resubmit. Artifact retention failures are explicit;
partial snapshots must not be used as qualified input.

## References and local verification

API syntax was checked against official Modal documentation on 2026-12-11:
[GPU requests](https://modal.com/docs/guide/gpu),
[CPU/RAM/disk configuration](https://modal.com/docs/guide/resources),
[function limits and lifecycle](https://modal.com/docs/sdk/py/latest/App),
[image source inclusion](https://modal.com/docs/sdk/py/latest/Image), and
[Volume commits](https://modal.com/docs/guide/volumes).

Local verification uses packet validation, a fake external provider boundary,
actual bounded local subprocesses, detached-child cleanup, snapshot corruption
checks and sustained-threshold counterexamples. These tests are not a Modal run.
The [target qualification runbook](issue33-a100-qualification.md) remains the
interpretation guide for measured rates, storage sizing and issue closure.
