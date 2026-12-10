# Process workers and generator profiling

The user's completed CUDA report selected 256 datasets per update. Resident
median throughput was 4,051.99 query targets/s, while fresh streaming reached
roughly 350–400. Two threads were slower than one, and queue sixteen helped
little over queue four. [Compact reported measurements](hosted-baseline.json)
retain the supplied report hash and scope. We checked report-level arithmetic;
the hosted raw packet was not supplied, so no independent raw-event audit or
causal diagnosis is claimed for that run.

## Change

The new notebook compares thread and spawned-process production at the same
batch size and queue-four depth, retaining the resident and serial controls.
Each backend has 1/2/4 workers where CPU affinity and conservative host-memory
projections allow. Spawned workers generate CPU tasks only, with one numerical
thread; the shared trainer remains in the parent. Task content, IDs and the
eight-stratum mixture are unchanged. IPC and decoding overhead count toward
throughput. Production coverage counts parent receipt, including process
transport, rather than only generator completion.

Each comparison retains per-stratum generation, validation, hashing,
serialization and CPU costs. The first four are wall times; CPU time is separate. Pipeline timings distinguish retrieval,
deserialization, episode preparation and learner wall time. One separate,
short, instrumented resident attempt retains Python and tensor-copy profiles.
It is excluded from calibration and throughput qualification and charged to
the overall allowance. CPU/CUDA copy operator totals can overlap and include
copies other than host-to-device; the trace identifies direction. No occupancy
or speedup claim follows from these diagnostic totals.

## Review and checks

Review base: `2edc2012e30f57f2c0b01be7964eb140b953bed3`.
Independent read-only spec review found no correctness findings. Standards
review found one low-priority duplicated-schema concern, addressed by a shared
local cost-column definition; the independent audit deliberately retains its
own checks. Focused re-review cleared the fix and failure cleanup.

Public delivery-interface checks cover thread/process content parity, bounded
queues, one-thread producer configuration, complete generator-cost accounting,
diagnostic artifact creation, exclusion of instrumented timing from verdicts,
and process cleanup after a real invalid-model failure. The first three new
checks failed before implementation and passed afterward. Failure cleanup also
checks the incomplete report and paused budget.

The initial exploratory local campaign completed 27 attempts in 209.94 seconds.
Source edits overlapped that campaign; it is not the final reproducibility
packet and supplies no frozen-source performance claim.

`make check` passed: 4,239 passed, one skipped, six deselected in 459.19
seconds, after static checks passed. Log: `/tmp/r0-process-check.log`.
Subsequent `make smoke` passed with a fresh output directory
`/tmp/r0-process-smoke`: 211 physical updates, 13.883114 seconds, exact recovery
and expected failure-fixture detection. Log: `/tmp/r0-process-smoke.log`.
Only the output path was overridden in the Make recipe.

| Controlled task | Training loss before | After 100 updates |
| --- | ---: | ---: |
| Regression | 0.535580 | 0.0186864 |
| Binary | 1.011965 | 0.0000497087 |
| Multiclass | 1.799790 | 0.0000784363 |

`make eval-smoke` remains unavailable because the T12 `eval` command has not
landed. No evaluation result is claimed.

The exhaustive suite passed: 9,336 passed, one skipped, all 9,337 cases executed
exactly once across eight shards. Longest shard: 1,562.64 seconds.
[Compact receipts and hashes](exhaustive.json). Reproduce with:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  make test-all TEST_JOBS=8 TEST_OUT=/tmp/r0-process-exhaustive-fresh
```

The retained console log is `/tmp/r0-process-exhaustive-console.log`. No runtime
source changed after these checks; the final publication adds only the pinned
notebook and verification evidence.

## Frozen-source local packet

Source `5e4f813c0704ec58ddd5eb09428156f21338791d` was clean, with an empty
source patch. `/tmp/r0-process-final` completed all 27 attempts in 213.513275
seconds: two batch pilots, one separate diagnostic and 24 comparisons. All
comparison verdicts are CPU_ONLY. [Compact local summary](local-summary.json).

The independent audit script passed: 26,304 measured query targets and 224
consumed generation indices checked across backends and repeats. It also checked
the per-generator cohort and pipeline-stage arithmetic. Report SHA-256:
`0c14e2bb61cc35043c03f29f9b64de96103040d0edeceb9c7ac1e1e68adbe614`.
The diagnostic retained a Python profile and an 8.1-MiB CPU operator trace; CPU
copy events do not establish CUDA transfer timing.

For this small CPU-only workload, median query-target throughput was 846.09 for
two processes versus 180.33 for two threads. This is a local observation, not an
estimate of the improvement on the target GPU workload.

The copied packet `/tmp/r0-process-final-copy` passed copy/readback and the same
raw audit. All 282 payload files matched; the payload contained 14,788,521 bytes. Supervised transfer cost was
4.131484 seconds; cumulative custody was 217.644759 / 600 seconds. Local mounted
filesystem copying does not establish hosted Drive durability.

```sh
python3 scripts/audit_supply_packet.py /tmp/r0-process-final
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/delivery_transfer.py \
  --source /tmp/r0-process-final --destination /tmp/r0-process-copy-fresh
python3 scripts/audit_supply_packet.py /tmp/r0-process-copy-fresh
```

An independent reviewer also recomputed the raw evidence, including exact worker
PID counts, per-generator cohorts and copy hashes. The retained
[independent audit program](independent_audit.py) is formatting-normalized and
uses the packet paths above. Run it with:

```sh
python3 docs/verification/issue33-processes/independent_audit.py
```

Its copy listing includes five expected source-only transfer bookkeeping files;
`copy_mismatches` must be empty. It is an additional review program, not the
notebook's supported audit interface.

The final notebook pins the source above, has empty outputs, compiles all code
cells, passes Ruff lint/format and regenerates byte-for-byte from
`scripts/build_supply_notebook.py`.


## Reproduction

Use a fresh output directory and the environment selected by the repository
README. This local command does not run hosted GPUs:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/supply_benchmark.py \
  --out /tmp/r0-process-fresh --device cpu --seconds 600 --repetitions 3
python3 scripts/audit_supply_packet.py /tmp/r0-process-fresh
```

The audit independently reconciles raw task identities across backends/repeats,
queue bounds, per-generator totals, pipeline stages, counts and throughput.
Process events must originate outside the trainer process and report one
numerical thread. `python-profile.txt`, `operator-profile.json` and
`operator-trace.json` live in the separately labelled diagnostic attempt.

The new hosted process-worker comparison, CUDA trace and Drive copy remain
NOT_RUN. The user starts the pinned notebook; the agent ran no cloud workload.
The local CPU walkthrough cannot establish GPU supply capacity or whether
processes will help on the target machine.
