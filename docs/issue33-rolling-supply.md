# Finite rolling CPU production and training

`RollingDeliverySource` is a public delivery source implementing `prepare`,
`next_batch`, `acknowledge`, `state_dict`, `restore` and `close`. Call `prepare()`
on CPU before allocating a GPU: it generates and verifies the declared startup
inventory. The first `next_batch()` starts a single background CPU producer,
which continues writing compact episodes while the learner computes. The source
uses the ordered manifest's existing request IDs; it never replaces failed draws.

Construct it with the exact manifest, immutable `source_revision`, complete
`learner_identity`, `storage_bytes`, `dataset_bytes_upper`, `startup_datasets`,
and optional `batch_datasets`, `metadata_bytes` and `evidence_out`. Queue settings are bound in
`rolling.json`; reopening with different settings fails. Startup must contain
complete batches and fit the byte cap. Select startup and capacity from the
production planner and measurements of the actual finite segment. The executor
does not infer conservative rates or establish that a finite buffer can cover
an indefinite production deficit.

The producer reserves `dataset_bytes_upper` before each draw. This bound must
cover the compact codec's array bytes, metadata and staging reserve, not just
the finished ZIP size. One generation and one serialization run at a time.
`metadata_bytes` reserves both ledger copies needed for atomic replacement.
All queue files, including staging, remain within `storage_bytes`; exceeding a
per-task bound or ledger reserve stops the draw. Backpressure waits for space,
not a replacement task. Generation workspace and decoded Python episodes need
additional RAM; this disk executor makes no host-RAM qualification claim.

A successful optimizer update calls `acknowledge()`. This **does not delete data**.
The caller atomically saves and fsyncs learner parameters, optimizer and source
state, then calls `commit_checkpoint(source_state, checkpoint_manifest_path)`.
The checkpoint lives outside queue storage. The executor records its hash and
publishes the durable cursor before deleting earlier tasks. The caller must
ensure that the checkpoint actually contains the supplied state: the source
checks file identity, not model checkpoint semantics. `checkpoint_required()`
lets the trainer checkpoint acknowledged work before a full queue blocks its
next batch. An unintegrated consumer receives an explicit checkpoint-required
error instead of waiting indefinitely for its own checkpoint.

On restart, the durable checkpoint file must still exist unchanged. Restore its
learner state and pass its source state to `restore()` before consuming. Updates
acknowledged since that checkpoint replay from retained compact files. Restoring
an older reclaimed cursor fails. Consequently the newest committed checkpoint
is the recovery boundary; older checkpoints are not independently resumable.
A crash between checkpoint publication and deletion leaves harmless extra input,
which recovery removes. One advisory filesystem lock prevents concurrent owners.
Use a local filesystem supporting advisory locks, atomic rename and fsync.

A draw is durably marked in progress before generation. A numerical failure,
refusal, byte overrun or process interruption persists its exact identity and
stops further generation. Restart does not rerun this draw; recovery requires
inspection and a separately bound new run. Corrupt/missing completed files also
fail without regeneration. Close waits for the current generator call; it cannot
interrupt arbitrary CPU generator code or guarantee a bounded shutdown time.

Compact files preserve training episodes, not complete generator provenance.
Each retained receipt includes the request identity, generated task content hash,
episode IDs and compact file hash; manifest and source reconstruct the recipe.
An append-only fsynced `events.jsonl` journal retains request documents, source/model
binding, task/episode/file hashes, strata, shapes, generation, encoding and hashing
times, failures, checkpoints and reclamation decisions after files are removed.
It lives in `evidence_out`, defaulting to sibling `<inventory>-evidence`; neither
directory may nest inside the other. Journal storage grows with the finite run
and needs its own disk allowance and retention policy outside `storage_bytes`.
The producer stops if evidence cannot be written. A produced event records a
verified encoded artifact; a subsequent interruption can still prevent its queue
publication and leaves a terminal interrupted draw. Read events alongside the
queue ledger when inspecting such interruptions. Monotonic timestamps are local
to a process; `time_ns` provides wall-clock event timestamps.

The journal supports exact recipe reconstruction and content comparison; it does
not retain full mechanism archives. Archive those separately if independent
full-task replay without generation is required. This queue is a bounded working
inventory, not a complete replay archive.

`metrics` exposes production count/time, producer backpressure time, consumer
wait, read time, and peak disk bytes including atomic ledger staging. Counters
cover this process only; durable journal records retain per-task production times
across processes. `measurements` provides the acknowledged batch records
used by `summarize_prepared_supply`; CPU/wait timing is not GPU occupancy. Persist
these results outside queue storage. Disk/CPU overlap, actual RAM, GPU utilization
and cold storage throughput remain target-host measurement obligations.

Focused verification:

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py pytest tests/delivery/test_rolling_inventory.py
```

The tests exercise real deterministic generation, concurrent production while a
batch awaits acknowledgement, byte pressure, durable reclamation, replay after
uncheckpointed updates, checkpoint loss, corruption, source/model binding, and
terminal storage failure. They are small CPU lifecycle checks, not A100 capacity
or supply qualification.
