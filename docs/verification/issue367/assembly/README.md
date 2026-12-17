# Stage 1 schedule assembly for #367

The [assembler](../../../../scripts/mixture367/assemble.py) reads only local
synthetic CPU inventories. It has no generator, training or submission
calls. Every source block must have its original `receipt.json`,
`ledger.jsonl` and `payloads/` from the pilot preparer.

## Inputs and run

Freeze the arm, recipe and consecutive block range before preparation.
Use the same block policy across seeds. Populate the plan with the exact
receipt hashes after preparation. Example structure for a two-block
control below the required supply (expected HOLD) follows.

```json
{
  "arm": "native",
  "seed": 36701,
  "recipe": "<64 lowercase hex characters from the pilot recipe>",
  "blocks": [
    {"block": 86, "path": "native/86", "sha256": "<receipt.json SHA-256>"},
    {"block": 87, "path": "native/87", "sha256": "<receipt.json SHA-256>"}
  ]
}
```

Resolve block directories relative to the plan file. A reviewer pins
the final plan file's SHA-256. Use a new destination on the same filesystem
as every source payload. Keep both inputs and outputs immutable since
the NPZ files share inodes. The cap covers logical payload bytes, schedule,
selection ledger and publication receipt. It excludes the separate source
inventories, which have their own storage budgets.

```bash
PYTHONPATH=src python scripts/mixture367/assemble.py "$PLAN" \
  --plan-sha256 "$PLAN_SHA256" --storage-bytes "$CAP_BYTES" --out "$OUT"
sha256sum "$OUT/published.json"
```

## Selection and evidence

- `history`, `revised-split` and `nine-wide` require ten complete
  1,008-task blocks from 2,400, 1,200 and 1,200 attempts per block
  respectively. Keep the wide, narrow, masked and skewed (`tail`)
  reservations for each task in every inventory. History keeps
  6,667 classification and 3,333 regression tasks. Revised split and
  Nine-wide each keep 6,488 and 3,512.
- `native` requires exactly 14 inventories × 1,200 draws (16,800).
  `equal-weight` requires exactly 20 × 1,152 (23,040).
  Stop on HOLD below 10,000 accepted tables even after all inventories.
  A different block count also puts the arm on HOLD.
  All accepted tasks from every predeclared control block enter selection.
  Round 10,000 times the accepted classification share to the nearest
  integer, ties upward, and allocate the rest to regression.
- Within each task preserve all reservations and take ordinary slots in
  ascending SHA-256 order of the JSON list [seed, arm, block, address].
  The integer seed is 36701 for S1 or 36702 for S2. Bring the retained
  slots back to proposal ledger order, then stably group inside each
  32-task window by active columns, task type and class count. The final
  16 tasks stay inside their own window. All tables have 3,072 context
  rows and 1,024 query rows. No replacement or retries are allowed.
- `selection.jsonl` records every attempt and decision. `before_grouping`
  and `slot` are zero-based. Refusals, accepted proposals left out by
  ranking and accepted surplus are retained in the ledger. The receipt
  includes input pins, count and exposure breakdowns, logical payload
  bytes and time. `prep_seconds` sums each input block's elapsed time,
  including rejected work. It does not measure CPU core-seconds, parallel
  elapsed time or settled costs.
- `HOLD` exits 1 with evidence and no ready directory. Invalid identities,
  corrupt payloads or insufficient storage fail before publication.
  `READY` binds a 10,000-table, 10,240,000-query schedule to the plan
  and selection ledger. Verify the pinned `published.json` digest,
  then use its `schedule`, `recipe` and `cap` with
  `delivery.open_prepared_mixture` on `OUT/ready`. Write consumption
  evidence outside the immutable assembly.

[Fixture tests](../../../../tests/workflows/test_pilot_assembly.py)
cover the quotas, reservations, seed changes, grouping, shortage handling,
digest and payload validation, storage and public source reads. Full Stage 1
pools and learner quality are not measured by these fixtures.

## Verify all 10,000 learner inputs on CPU

Pin the published receipt separately. Run only on a READY directory.
Choose a new output directory outside the pool.

```bash
PYTHONPATH=src python scripts/mixture367/pilot.py \
  --pool "$OUT" --sha256 "$PUBLISHED_SHA256" --out "$AUDIT"
```

[The audit](../../../../scripts/mixture367/pilot.py) verifies the ledger and
schedule digests, opens the public prepared source and packs every table
on CPU. It checks active columns, 3,072 context rows and 1,024 query rows
per table. It returns a width histogram and no launch permission.

## E0 CPU evidence

[The fixture](../../../../tests/delivery/test_pilot_367.py) trains a tiny
learner on eight local synthetic tasks, four updates with two tasks each.
The uninterrupted and restarted runs produced identical weight fingerprints.
All four retained checkpoints reopened with the expected cursor. The
fixture is too small to pass pilot exposure checks.

With five heads and one tail, a uniform beta prior yields predictive
probabilities 6/8 and 2/8. One head and one tail in the two queries give
mean summed Brier 0.625. The oracle matched those hand calculations.
For a separate untrained learner, changing only query labels or reversing
query order and undoing the permutation gave maximum prediction difference
zero. Reversing the context class balance gave maximum difference 0.00953.
This checks access to context and isolation of query labels. It cannot
establish transfer.

## Operator boundary

The CLI only audits CPU inputs. On a separately qualified A100 worker,
`operator_run` accepts a pinned publication and matching pinned packing
report. It does not submit a job or validate billing. Piotr owns the
spending cap, kill switch, token and launch. The operator must enforce
the #34 admission decision and the separate S2 authorization externally.

The 200-update probe permits batch 4 or 8. The deciding run uses 2,500
updates at batch 4. Both use the small 512-slot profile, AdamW, peak
0.0003, warmup and cosine decay, weight decay 0.01 and gradient clipping at 1.
The full run saves the untrained model at step 0 for local comparison.
The training adapter retains updates 625, 1,250, 1,875 and 2,500 outside
ordinary two-checkpoint rotation. Only 2,500 decides. Keep each run
in a fresh directory. The CPU restart test exercises recovery from
one retained checkpoint. The adapter does not authorize or retry a
failed paid run.

`measurement.json` records learner wait, throughput, peak allocated
memory and MFU. Timing includes optimizer updates and checkpoint
verification. It excludes pool publication and initial source opening.
MFU uses three times the per-slot forward matrix and attention FLOP
count divided by elapsed seconds and 312 TFLOPS. Classification uses
the full classification head and label lookups. The count excludes
elementwise and recomputation overhead. Use separate cost receipts
for wall time, preparation, storage and evaluation. Actual GPU and
full-pool results are **NOT MEASURED**.

## Watch the five runs

Use the operator worker's stderr in Modal logs. Call `operator_run`
directly inside the worker, preserving stderr rather than capturing it.
Filter for `pilot_progress` and the arm name. Every ten updates by default,
and at the final update, the line identifies the arm, seed, phase,
step and total, window mean loss, learning rate, gradient norm, tables
consumed, tables/s, steps/s and attempt prefix. Change `log_every` to a
positive integer on the adapter. Start, checkpoint and finish lines use
`pilot_start`, `pilot_checkpoint` and `pilot_finished`. The process
flushes each line. Keep the final measurement and checkpoint digests
for audit. A progress line does not certify training quality or cost.

For example, this is a CPU fixture line from the History test.

```text
pilot_progress arm=history seed=36701 phase=fixture train step=2/4 loss=1.47868 lr=0.001 grad=8.998 tasks=4 tables/s=10.26 steps/s=5.13 attempt=830978e7
```

Local progress does not need a W&B account. Supply the operator's
`entity` for offline W&B in project `r0`. Keep that project private.
The trainer records aggregate metrics every ten steps and flushes any
remainder at finish. Each attempt has a distinct ID grouped under the
training run ID. Arm, seed, phase and batch appear in the summary.
Offline files stay under `training/attempts/<attempt_id>/wandb`. There
is no hosted sync or artifact upload. If the SDK cannot initialize,
the start line says `wandb=unavailable`. Check the local attempt's
`trace.jsonl` for tracking failures. Omitting the entity keeps W&B off.

CPU verification with W&B 0.31.3 produced five completed fixture runs
and one incomplete attempt before the native resume. Local record
inspection found the expected labels and aggregate metrics and no
artifact records. Live Modal output and hosted W&B remain unverified.

## Resume at a retained checkpoint

Keep the complete worker output on persistent storage, including the
training budget, run identity, attempts, checkpoints and `resume.json`.
Keep the same output path and mount. Save the `resume_sha256` printed
in the trusted checkpoint log separately. To pause deliberately, pass
`stop_after=625`, `1250` or `1875` to `operator_run`. The worker
returns INCOMPLETE. The short probe has no intermediate retained point.

On a separately approved restart, repeat the original operator call with
the same publication, packing audit, budget limits, log interval, entity
and batch. Remove `stop_after` and supply the saved `resume_sha256`.
Use the same software and device environment. This validates the receipt,
original publication, configuration, prior checkpoint digests and persisted
update count before restoring optimizer, model, RNG, source cursor and
step. Consumption and tracking records use a fresh attempt. The original
run ID and checkpoint history remain. Time and input wait from the saved
prefix are included in training metrics. Worker downtime, startup and
failed attempts must still be reconciled in the #34 cost ledger.

This supports explicit boundary restarts. It never schedules a retry.
An active budget, updates spent after the last published boundary, a
missing output tree, a changed checkpoint or a finished run prevent
continuation. Preserve the evidence and review charges with the operator.
Never reset the budget to work around an interruption.

## Repeated quality failures

Across accepted blocks, distinct draw addresses can yield identical
constant arrays. The assembler permits a repeated source digest only
when every occurrence failed quality, was never accepted or selected
and has zero bytes and no payload digest. Both refusals stay in the
cost ledger. A collision involving any accepted source still invalidates
assembly. Address, proposal identity and payload uniqueness are unchanged.

In the S1 equal-weight blocks 101 and 102, graph/mlp regression addresses
117120 and 118056 both failed for a constant target. Replaying these two
blocks retained 2,304 attempts, 807 refusals and 1,497 held candidates.
Neither address received a slot. The two-block input correctly remained
on HOLD because all 20 blocks are required.

### Matching measurements to evidence

The completed operator measurement binds the exact packing report in
`audit_sha256`. For attempt i in order, `consumption_sha256[i]` covers
`consumption-i/events.jsonl` and `trace_sha256[i]` covers
`training/attempts/<attempt_id>/trace.jsonl`. Keep all attempt directories,
including the ones that ended early. The measurement records the optimizer
class and forward precision. A CPU fixture reports fp32. The A100 profile
uses bf16 autocast with fp32 parameters. These hashes help compare scheduled
and acknowledged tasks after a restart. They do not prove provider billing.

The optional `stage_a_peak_gib` argument to `operator_run` accepts a
previously qualified peak for Stage A with activation checkpointing off.
Use only a comparable A100 measurement covering the intended shapes and
batch policy. A 256-column compute-only result does not qualify 512-column
tasks. Without that measurement keep the default. The #402 trainer requires
a positive, finite measurement below 64 GiB to disable checkpointing and
the pilot checks the runtime limit. Older trainers reject a supplied value. Keep the
same setting across compared arms and restarts. No A100 peak has been
measured here.

### Startup, progress and the probe

`pilot_open` precedes opening the pinned schedule. Training skips the directory
listing and upfront payload scan. Four readers check the size and SHA-256
of each file when fetching it and decode those exact bytes. A corrupt or
missing task stops the run before that batch reaches the learner. Unused
payloads and extra files are outside this check. Prefetch stays within
the scheduled training prefix. The separate packing audit still verifies
the entire directory and reports `stage=verification` progress.

`pilot_start` includes the current attempt's `open_seconds` and
`setup_seconds`. Setup starts at entry to the training loop adapter and
includes source opening and trainer construction or restore. Never add
opening to setup again. The same two fields appear in the attempt's
offline tracking summary. Pinned restart receipts preserve the startup
records. A completed operator measurement contains those records in
`startup` and the cumulative setup time in `setup_seconds`. A restart
from a previous format without startup data leaves the total unknown.

After writing the completed measurement, `pilot_measurement` prints the
arm, seed, steps, batch size, setup and training seconds, tables/s, wait
fraction, peak GiB, training TFLOPS and MFU. Both fractions use units
from 0 to 1 for 0% to 100%. The throughput denominator remains training
seconds, including scheduled checkpoint verification. Setup and training
together still omit the operator environment, prechecks outside the
adapter, evaluation and some finalization. Use provider and #34 records
for costs. Account for startup once per attempt in cost estimates.

The [CPU supply comparison](supply/README.md) separates startup, reading,
packing and the modeled A100 demand under the proposed MFU targets.
