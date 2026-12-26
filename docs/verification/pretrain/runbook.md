# Offline preflight and review

The CLI has **no paid path**. Even with an explicit dollar cap, `--submit`
exits before packaging, loading the provider, creating a job directory
or reserving funds. The old rehearsal dispatcher rejects a main packet.
Only the [guarded lane](../../adr/0004-guarded-agent-compute-lane.md) may
eventually start a main worker. The current workflow runs a different
trainer and its 90-minute limit is too short for the longest calls here.

## 1. Build one or all schedules

Use the repository's verification environment and a clean, committed
source tree. Run these commands from its root. They use local files only.
The source archive must be the pinned upstream tree with its original
`upstream.tar.gz` sibling. The ledger root must contain the ten sealed
historical reservation logs. The full development panel is unnecessary
for planning. Keep private packets, histories, weights and data outside Git.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=
work=$(mktemp -d)
for n in 40000000 45000000 50000000
do
  python -m pretrain.prepare --tables "$n" --jobs 4 --out "$work/plan-$n"
  cmp "$work/plan-$n/plan.json" "docs/verification/pretrain/plan-$((n/1000000)).json"
  python docs/verification/pretrain/chains.py --tables "$n" --schedule "$work/plan-$n"
done
```

`windows.jsonl` contains every window, its shape digest and exact work
counter. `segments.jsonl` groups adjacent windows within a stage into
single attempts. `plan.json` reports the exposure and price summary.
The preflight rechecks the approved SHA-256 of every inventory and
independently binds the three stage digests. It reconstructs the requested
segment from the inventory. Editing a summary cannot change a training
window or lower the budget check. The last command reconstructs all
segments through the actual worker and reconciles each planned window
with the live logging FLOP counter, specialist counts and batch count.
It exercises no model weights and credits zero tables.

## 2. Inspect a private packet

For each candidate, explicitly set `n` to the desired total. Point
`prior` and `ledgers` at the local verified inputs described above.
For example, the following prepares just the first 10,000-table pilot
for the 40M inventory. The pilot would count inside the 40M.

```bash
n=40000000
python -m pretrain.launch --tables "$n" --segment 0 \
  --schedule "$work/plan-$n" --root "$work/run-$n" \
  --upstream "$prior" --ledgers "$ledgers" \
  --packet-dir "$work/packet-$n"
```

The CLI prints `status=DRY_RUN paid_submission=LOCKED`. Without
`--packet-dir` it discards the packet. A retained packet gets its own
fresh directory containing `packet.json`, `initial.pt` for the first
stage, the code archive and the verified upstream archive.
The worker archive excludes the development loader, scorer and data.
An optional `--cap-usd` tests a lower ceiling. It grants no authority.

`fits` compares the **remaining reservations** with remaining headroom.
A smaller pilot can fit even when the full plan does not. After a booked
pilot, all credited attempts must match the same code, source digest,
total and schedule. A source change calls for a new decision.

### Optional CPU initialization

Use only a private archive that you just built from a trusted checkout.
The [initialization check](initial.py) uses the code inside that archive.
It restores both starting models, runs the entire fixed 256-table panel,
writes a step-zero checkpoint and validates the two pending review scopes.
This can take over an hour on CPU because six examples have 60,000 rows.
It gives zero training credit. A fresh packet is required for a repeat.

```bash
script="$PWD/docs/verification/pretrain/initial.py"
updates="$PWD/docs/verification/pretrain/updates.py"
(
  set -e
  cd "$work/packet-$n"
  python - <<'PY'
import hashlib
import json
import tarfile
from pathlib import Path
source = Path("r0.tar")
if hashlib.sha256(source.read_bytes()).hexdigest() != json.loads(Path("packet.json").read_bytes())["source"]:
    raise ValueError("archive differs from packet")
Path("worker").mkdir()
with tarfile.open(source) as archive:
    archive.extractall("worker", filter="data")
PY
  cd worker
  export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366"
  python -BPu "$updates"
  python -BPu "$script" --threads 4
)
```

The [optimizer check](updates.py) uses a separate, disposable copy
of each model. Eight microbatches of eight random 128 × 8 inputs give
one 64-table update per specialist. CPU execution uses an FP32 grid.
The low-precision grid correctly refused the CPU run without BF16
autocast. Only a live GPU check can attest to the deployed BF16 path.
In the 40M pilot archive the classifier and regressor changed 17,593,257
and 21,012,411 parameter entries respectively. Both optimizer states
were populated and the weights remained finite. The check saves no
updated weights. The initialization check reloads the untouched files.

Back in the repository, point `--stage-dir` at
`"$work/packet-$n/step-zero"` in the CPU review command below. A partial
receipt at step zero does not authorize training.

## 3. Read the console in order

| Line | Interpretation |
| --- | --- |
| `stage=heartbeat` | Worker process remains active, seconds left and last committed stage cursor. The cursor can stay fixed during compilation and prefill. |
| `stage=supply` | Accepted and refused proposals. Accepted work may be queued. |
| `stage=performance` | Global consumed and optimizer-applied tables, segment progress, elapsed tables/s, segment ETA and latest **synthetic** Skill with its step. |
| `stage=loss` | Current shape and loss. Classification cross-entropy and regression pinball use separate rolling means weighted by tables over the last 50 microbatches of that head. LR and gradient refer to its last applied update. |
| `stage=utilization` | Active learner MFU, compute-only MFU, segment MFU, input wait, queue-only time, stalls ≥100 ms, peak allocated and reserved GiB. |
| `stage=host_memory` | Cgroup usage and peak, proportional set size and limit in GiB. Missing counters appear as `na`. |
| `stage=validation source=synthetic` | Fixed 256-table macro Skill, per-task scores, change from stage entry, 60k slice, classification accuracy and AUC, regression R² and alert. |
| `stage=validation source=development` | A queued snapshot on the worker. On the separate CPU host it reports scope, context, Skill, AUC, R², recall and relative loss. The two lines have separate statuses. |
| `stage=validation_detail` | Per-task Skill, normalized accuracy, log loss, regression RMSE and collapse diagnostics. |
| `stage=checkpoint` | Durable stage cursor. The paired optimizer states, RNG and committed input journal agree here. |
| `stage=segment_complete` | Worker finished. The totals are provisional until the local audit. |
| `stage=audit` | Reconciled table count, graph fits, extra draws, Equal-weight count, refusals, exact boundary count and actual hardware gates. |

The learner heartbeat runs every 30 seconds. Performance, loss and
utilization appear on the first and last microbatch,
at about 15-second intervals and immediately on an alarm or ≥1 s queue
stall. Each uses the stage and combined optimizer step. Heartbeats cover
the gaps before the first update or during a long operation.

`compute_mfu_pct` uses synchronized model work only. `learner_mfu_pct`
adds exposed queue, staging and transfer time to the denominator.
`segment_mfu_pct` also includes in-interval checks and saves. The gate
compares waiting with active learner time. A slow checkpoint cannot
improve this percentage. A few spikes in mixed losses call for reading
the matching head's rolling loss, pre-clip gradient and validation curve.

### A worked log example

The first 10,000-table Rising segment had 81 microbatches and 74 optimizer
updates. Replaying its original input journal and trace through the new
logger matched the saved audit's elapsed wait, FLOPs and table count.
These lines are shortened and wrapped. They describe the earlier small
pair. The new main pair has yet to train.

```text
stage=performance phase=A step=74 processed_tables=10000/1000000
  optimizer_tables=10000 segment_tables=10000/10000 tables_per_second=143.66
  last_synthetic_skill=-0.07276 skill_step=0
stage=loss phase=A step=74 shape=1154x7 batch=123 head=class loss=1.28424
  class_ce=1.75405 class_lr=0.000799998 class_grad=4.867
  reg_pinball=0.38494 reg_lr=0.000799998 reg_grad=0.096 alert=none
stage=utilization phase=A step=74 learner_mfu_pct=2.975 compute_mfu_pct=3.015
  segment_mfu_pct=2.594 wait_pct=1.32 wait_passed=True queue_pct=0.02
  input_s=0.000 stalls_100ms=0 peak_gib=68.05 reserved_gib=72.54
```

The latest Skill still belonged to initialization. The first 1,000-step
probe had yet to run. The allocator had reserved 72.54 GiB but peak
allocation was 68.05 GiB. Input wait passed while both MFU checks would
have failed the main gate.

For comparison, a [separate CPU replay](offline-rising.json) of the
last Rising checkpoint produced the following 4k score. Here `phase`
identifies where the weights came from and `scope` identifies the panel.

```text
stage=validation source=development phase=C scope=A step=354
  datasets=48 context_cap=4096 splits=2 skill=0.36359 binary_auc=0.80703
  multiclass_auc=0.95105 r2=0.71529 minority_recall=0.37124
  relative_loss=0.51969 seconds=191.53937 cached=True
```

## 4. Review locally when a guarded call has returned

The operator keeps a verified local copy of the training checkpoint,
journal and review requests. This command is safe to repeat and works
without an A100. Select only the approved TabArena development folder.

```bash
python -m rehearsal.offline_review --stage-dir "$run/A" \
  --tables "$local_development" --threads 4
```

When a main reservation and successful return are available, use the
latest segment index for `i` to audit the call before requesting the
same CPU review.

```bash
python -m pretrain.launch --verify --tables "$n" --segment "$i" \
  --schedule "$work/plan-$n" --root "$run" --ledgers "$ledgers" \
  --dev-tables "$local_development"
```

A local `--evidence-dir` can restore a partially received
file set against the saved result manifest. It never submits a call.
Recovery verifies cached bytes and restores the parked parent when
interrupted between directory renames. A second delivery of the same
complete result is idempotent.

Keep the reservation, result, handoff, trace, journal suffix, metrics,
target receipts and audit for every successful attempt, along with the
stage directories and their CPU receipts. Intermediate verification
checks the prior audit digests, counts, performance gates and reviewed
parents. Final verification replays every successful segment against the
stage journals on the CPU host. Allow time for this local pass after the
worker exits. The completion record links to the last audit, which binds
its reservation and thereby the preceding audit back to table zero.

The synthetic probe uses the same forward pass for every diagnostic.
Each table contributes one score to its size and task bucket. The four
size buckets have equal weight within a task. Binary AUC uses the
positive-class probability. Multiclass averages defined one-vs-rest
contrasts. Tied scores count as half a win. R² uses the mean query label
as its metric reference. Its value can be negative.

Both the coefficient of determination and AUC are diagnostics. Skill
uses `(constant loss − model loss) / (constant loss + model loss)` with
Brier loss for classification and RMSE for regression. Constants come
from context only. For development, average the two splits of each
dataset, then average within tasks and across the three tasks. The fast
slice has nine datasets at up to 2,048 context rows. The full panel has
48 at 4,096, 10,000 and 60,000 context rows respectively. Each split
has 128 queries. The [original #367 comparison](../rehearsal/rising/results.md)
uses 40,837 different original query positions and its own score.
Never compare these protocols as one time series.

Each snapshot is a request at step zero, each 5,000 combined updates
and stage exit. Full reviews run at entry and exit. A checkpoint's
`offline/<digest>.curve.json` holds the measured curve. Cached scores
are bound to the exact snapshot and scope. No development data,
predictions or optimizer tuning traverse this boundary. Only aggregate
gate receipts go back. A rejected review remains a stop across restarts.

## 5. Decide whether work may continue

- The inline 256-table check runs at entry, each 1,000 combined updates
  and exit. It covers three tasks at 1,024, 4,096, 10,240 and 60,000 rows,
  each with eight features. A per-task Skill decline greater than 0.02
  from entry stops the learner. Loss and gradient alarms operate before
  mutation. Each optimizer update also checks finite weights.
- The CPU gate rejects two consecutive increases in fast development
  relative loss or a worse full-panel exit. A pending request cannot
  authorize the next segment. B to C also requires at least 0.01 better
  relative loss on B's full-context slice.
- Check every segment, including the last, for ≥30% active and compute
  MFU, <5% wait on all and short tables, peak ≤72 GiB, and no numerical
  or identity failure. The target band starts near 65 GiB. Lower memory
  alone does not force a failure. The final receipt additionally requires
  all training counts, 200 boundary examples, the CPU review and a real
  optimizer restart at the final cursor.
- A charged attempt that ends by a recorded kill or termination signal
  can only be previewed again with `--retry-of` naming that attempt.
  Reuse the last approved parent, keep the full reservation and give the
  preview a new attempt ID. Reject a success, an ambiguous return, an
  ordinary error or a numerical stop. There is no automatic resubmission.

## What remains before launch

| Owner | Open item | Blocks |
| --- | --- | --- |
| Operator | Choose 40M, 45M or 50M and authorize a bounded pilot separately | First paid attempt |
| Guarded lane maintainer | Support the exact packet, sealed budget and kill switch, trusted revision, CPU smoke, isolated attempts, evidence return and reviewed-parent restore. Reconcile the 90-minute workflow timeout with the schedule. | Every paid attempt |
| Experiment owner | Qualify the live 64-core producer and A100 together, then reprice using their measured clocks | Continuing beyond the pilot |
| Experiment owner | Verify full held-out stage decisions on CPU and inspect the curves and refusal counts | Each transfer and eventual release |

All main GPU and live-training results are **NOT_RUN**. The first call
does not authorize any future call. No experiment here opens D16 or #25.

## 6. Account-specific cost check for the 45M exception

The baseline above records the shared launch policy. The 45M campaign has
a separate, owner-approved local exception. It grants no standing permission
to launch other jobs. Both shared submission commands stay locked. The local
operator has one process lock and enables one named segment at a time.
The cap is $1,500 across all its attempts. Reserve the entire worker limit
before contacting the provider. Keep a separate allowance for storage and
transfers. A reservation is consumed even if the worker is interrupted.
Never issue the same attempt twice, even if a ledger was reformatted.

The hourly inputs for the metered reservation come from the account rate
card on 2026-12-23. Recheck these fields on the authorized account before
each booking. A later rate change requires another calculation.

```bash
modal billing rates --json | python -c '
import json,sys
rates=json.load(sys.stdin)
for key in ("gpu_hour_cost_a100_80gb","cpu_hour_cost","mem_gib_hour_cost",
            "egress_gib_cost","volume_storage_gib_month_cost"):
    print(key, rates[key])'
```

The A100 costs $2.69 per hour. Adding 64 cores at $0.04730 each and
48 GiB at $0.008 each gives $6.1012 per hour. Egress is $0.04 per GiB
and volume storage is $0.09 per GiB-month before allowances. To reproduce
the compute reservations after step 1 with the same environment, run

```bash
python - "$work/plan-45000000/windows.jsonl" <<'PY'
from pathlib import Path
import sys
from pretrain import metered, prepare, segments
calls=list(segments.partition(prepare.read(Path(sys.argv[1]), 45_000_000)))
print(metered.price(64, calls[0]["timeout"]), metered.reservations(calls))
PY
```

The first call is independently capped below $2. At every continuation,
report both measured MFUs and any shortfall. Sub-30% throughput can qualify
only with a positive measurement, a priced remaining schedule within budget,
both waits below 5%, peak allocation at most 72 GiB, and all checkpoint,
quality and parity checks. The first call of B or C is a qualification
using the slower of the historical calibration and that calibration adjusted
for observed slowdown in the preceding stage. Replace this extrapolation with
the new phase's measurements as soon as it returns.

After an interruption keep the original volume untouched. For a fresh attempt,
use a new empty volume with only the exact approved stage files and journals
restored from the last local handoff. Verify all restored digests before
spending. Do not copy the local offline folder. A failed pilot or a quality
stop requires investigation and cannot advance the cursor.
