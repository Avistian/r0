# Recovery and training health

**A smooth start is insufficient evidence of stable training.** The
[Curie training log](https://github.com/Avistian/curie-llm/blob/331e6108a97c89e3144d8d482f9c49ea113144da/docs/MATH_PLAN.md#L367)
reports divergence at 44,000 and 58,800 updates. The [later checkpoint
analysis](https://github.com/Avistian/curie-llm/blob/331e6108a97c89e3144d8d482f9c49ea113144da/docs/AFTER_CPT.md#L36-L40)
also records a drop in earlier-task performance despite stable optimization.
These are different models and workloads. The lesson for r0 is to monitor
both the optimizer and retained performance.

## The proposed stops

- Maintain separate histories for classification cross-entropy, regression
  pinball loss and the pre-clip norm of each specialist. A nonfinite value
  stops work immediately. During gradient accumulation weight the loss by
  table count and check the full optimizer update.
- Use the first 20 updates of each head to estimate its mean. A long
  exponential average initialized at the first observation still gave that
  observation about 68% weight at update 20. This could hide a spike or
  trigger one after an unusually small first batch.
- After calibration use a 100-step exponential average. Flag loss above
  twice its baseline or a gradient norm above five times its baseline.
  Exclude flagged points from the baseline. Three flags in five updates
  halt the stage before applying the offending update. Retain the observations.
  Never silently discard a batch. These are engineering thresholds.

## Stage policy

Start each stage with a fresh optimizer and a separate warmup on each
specialist. The [stage settings](../../../scripts/graph_supply/stability.py)
and [fused AdamW schedule](../../../scripts/graph_supply/step_training.py)
use FP32 master parameters, 0.01 weight decay, a 1% ramp rounded to the
nearest update with a minimum of one, then cosine decay to 10% of peak.

| Stage | Maximum rows | Peak learning rate | Norm clip |
| --- | ---: | ---: | ---: |
| A | 4,096 | 0.001 | 10 |
| B | 25,000 | 0.000125 | 10 |
| C | 60,000 | 0.000025 | 1 |

A [single-head session](../../../scripts/graph_supply/stage_checkpoint.py)
asks an external validator for higher-is-better scores at step zero,
every 5,000 optimizer updates and the final update. A missing metric,
a nonfinite score or a drop greater than 0.02 from the initial panel
halts the run. There is also a local STOP file. A successful evaluation
or an elapsed half hour triggers a checkpoint at an update boundary.
A stage transition loads weights only and resets optimization.

A pair can be saved only at a clean boundary for both specialists. Verify
that the seed, offset, stage and input plan match. Preserve independent
steps, consumed tables, moments and monitor state. Commit the checkpoint
before publishing its digest and cursor in an atomic manifest. Keep
three generations and use a fourth slot during replacement. Load
with weights-only deserialization. Never treat a
restart on a different CPU as exact until the prepared inputs match.
A [replay check](../../../scripts/graph_supply/input_replay.py) covers
ordered addresses, features, labels and normalization before transfer.
Timing can change the order in which the first run consumes batches.
The retained order and overflow allocations are part of the receipt.

The [transition checks](../../../scripts/graph_supply/stability.py)
require parity, exact recovery, a forecast within remaining funds, less
than 5% wait for both the overall and short intervals, at most 72 GiB
allocated and at least 30% MFU. At B and C both earlier task families
must retain scores within 0.02. At C a long-context gain of at least
0.01 is required. These cutoffs are working assumptions. None of the
recovery fixtures constitutes evidence of retention or a long-context
gain. The [measured utilization](qualification.md) blocks promotion.

## Verification ladder

1. The [single-model check](recovery7.jsonl) restarts halfway through
   300 CPU updates in each stage. The [two-model check](pairedRecovery2.jsonl)
   uses 150 small deterministic windows per stage. It restores after
   75 and compares all 225 remaining updates across 600 tables, including
   the final weights, optimizer state and moving statistics. Stage
   transitions here use deliberately passing synthetic evidence. They
   exercise the state machine, independent of the actual stage decision.
2. The [A100 restore check](gate-recovery.csv) verifies both paper-size
   models after measuring the synthetic shapes and before training on
   newly generated data. This was an in-container restore.
3. For an independent check with diverse inputs, three local CPU workers
   generated [three consecutive windows](saveTripleA.jsonl) of 2,000
   accepted C128 tables. They consumed 4,520 graph draws with distinct
   origins, 1,090 further disjoint emissions and 390 Equal-weight tables.
   There were 11,811 refusals. The windows are smaller than the proposed
   40,000-table production windows. Saved input tensors remained local.
4. [Train both heads](../../../scripts/graph_supply_audit/cpu_follow.py)
   with a small CPU configuration and a target of 64 tables per update.
   Split only along the batch dimension. Each window contains 1,336
   classification and 664 regression tables. The [90 updates](cpu-windows.csv)
   produced zero alarms. Restore at 4,000 tables and replay. The remaining
   [2,000 tables and 29 updates](cpu-restart.csv) matched exactly in loss
   history, weights, optimizer and monitor state.

| Window | Classification updates | Cross-entropy | Regression updates | Pinball loss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 20 | 2.1711 | 10 | 0.3964 |
| 2 | 20 | 1.7398 | 11 | 0.3771 |
| 3 | 20 | 1.4713 | 9 | 0.3808 |

These are training losses on changing tasks. They cannot establish
predictive performance on a fixed panel.

## Alerts are also a source of risk

I [replayed](../../../scripts/graph_supply_audit/alarms.py) the optimizer
records from 14 completed live A100 experiments. Across [1,284 logged
updates](guard-history.csv) the monitor with the corrected initial
mean raised nine regression warnings in four experiments. No run reached
the stop rule. The earlier alarm counts are preserved alongside the replay.

I also tried an intentionally easy regression problem with the same
linear rule on every table, a tiny CPU model, four batch sizes and several
warmup schedules. The [stress results](guard-stress.csv) show 19 stops
in 20 short trials. The initial raw two-table run stopped at attempted
update 29. Normalization helped in one setting. Loss was falling in many
of these runs. Large gradient jumps during rapid learning can trip this
guard even if loss is falling. This is a risk for future training.

Keep the stop in place while collecting the first long traces for the
actual distribution. Inspect the offending batch, loss, head, norms,
input digest and retained panel before resuming. Do not retry with a
different sample or automatically relax the limit. The current tests
do not establish a safe 50-million-table run. A production controller
would still need to coordinate both heads' periodic evaluations, durable
cross-host checkpoint storage, cursor recovery and real budget accounting.

## Paired validation in the training loop

For new runs use the [fixed synthetic and local development
checks](monitoring.md). They add a combined optimizer clock, explicit
boundary checks and a separate set of snapshots for development review.
The following protocol reproduces the earlier synthetic-only drills.

[The classifier and regressor](../../../scripts/graph_supply/paired_session.py)
use separate training clocks and immutable baseline scores. A training
caller passes the session to
[the calibrated consumer](../../../scripts/graph_supply/variable_gpu.py).
The validator receives one specialist in evaluation mode with gradients
disabled. Validation runs at update zero, each multiple of 5,000 on that
head, and the head's final update. The caller must supply a versioned,
fixed synthetic panel. A version mismatch prevents restart. As with the
single-model check, a score more than 0.02 below its reference stops the
session. A STOP file, unexpected shape, failed callback, or missing or
nonfinite metric also stops it.

A successful periodic check or elapsed 1,800 seconds requests a save.
The two specialists must flush and agree on the cursor before publication.
The last boundary in a chain also requests a save. A failure during
validation prevents that window from being committed. A checkpoint stores
both baselines. When an operator explicitly restores the previous
generation after a missing or damaged file, the next save uses the
free slot. It checks that the index has not changed and preserves the
last healthy copy. The system refuses to republish equal progress over
a healthy newer generation. The original speed probes did not run
validation callbacks, so the cost of the eventual full panel remains
unmeasured.

### Repeat the recovery exercise

Run [check_pair.py](check_pair.py) from a checkout containing
`fa32455b96a819bb529e37a6c9891e6a0b6341d5`. For example, from the
repository root, with the project environment active, use

```sh
D=docs/verification/graph-supply
PYTHONPATH="src:scripts:scripts/mixture366:scripts/mixture367:$D" \
  python -BP "$D/check_pair.py" docs/evidence/paired-recovery-fresh
```

The [results](guarded-recovery.csv) use the small CPU profile. Each
stage has a separate fresh start and trains on 1,200 tiny synthetic
linear tables. The drill temporarily reduces the validation period to
150 updates. A disjoint set of 16 tables per head measures the
exponential of negative mean loss. The thresholds and save logic are
unchanged. This is a functional exercise on simple targets. No
promotion results or performance estimates use those scores.

For each stage, set aside the newly written final test file, restore
the backup at 600 tables, and repeat the remaining 600. All 150
classification and 75 regression updates per stage reproduced the
original trajectory, validator scores, model weights, optimizer
moments and health history. The repaired current file and the backup
both passed their digest checks. A preliminary drill with the original
final file still in place correctly refused to overwrite equal progress.

## Completion in the variable-size campaign

An update count depends on when batches finish. For example, with a
target of 64, one classification window can arrive as groups of 32,
32, 64 and 4 tables. The specialist does three updates. If they arrive
as 32, 64, 32 and 4 tables it does two. Both used all 132 tables. The
model trajectories can differ, so preserve the order during recovery.

Each training window flushes its last short accumulation independently
for each task. For a window with `n` tables of one task and target
`T`, at most `ceil(n / T)` optimizer calls are needed for that task.
Every update except the final one must have at least `T` examples.
Sum those limits across the windows in the stage. These are **upper
bounds**. Do not stop a stage or move to the next one based on update
counts alone.

| Stage | Windows | Classification tables | Classification limit | Regression tables | Regression limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1,227 | 32,706,438 | 256,324 | 16,350,762 | 128,775 |
| B | 343 | 555,120 | 4,455 | 267,280 | 2,399 |
| C | 101 | 81,270 | 703 | 39,130 | 402 |

The [full-plan check](specialist_limits.py) compares independent sums
with the inventory implementation. At a target of 128, the
[limits](specialist-limits.csv) cover 33,342,828 classification and
16,657,172 regression tables. No examples are shared between the two
counts. The classification and regression learning rates are functions
of the fraction of that head's own tables consumed. The warmup uses the
same rounded ramp as above. The final update reaches 10% of peak even
when arrival order changes the actual step count. Numerical checks
and periodic validation still run on optimizer updates.

Both optimizer plans must bind the input inventory before a campaign
can create its first checkpoint. Every chain is checked for its
expected stage, positions, policies and shape hashes. At a boundary
the table totals must match the prefix **separately for each task**.
The transfer gate checks inventory completion and the last validated
table totals in addition to the promotion evidence required above.

### What survives an interruption

Before the parent gets the last acknowledgement, the online learner
writes the prepared batch digest, ordered slots, addresses, local group
number, seed, window offset and overflow grants into its event log.
Every checkpoint saves a byte count and SHA-256 digest after flushing
that prefix to disk. A changed or shortened prefix invalidates recovery.
If a later log entry was only partly written, the loader preserves
those uncommitted bytes in a separate file before recording the restore.
Keep the feeder's full proposal and refusal records for independent
checks of all attempts.

`stage_checkpoint.replay_inputs` reads only committed windows, removes
work superseded by a restore and sorts overflow grants by allocation
address. The delivery sequence remains in learner order. The
[rollback test](../../../tests/generation/test_graph_supply_session_inventory.py)
makes the producer deliver two groups in a different order than their
grants, loses the newest checkpoint, restores its predecessor, replaces
the second window and appends a torn event. It then verifies the
reconstructed chain and the second window alone. A separate
[lost-response test](../../../tests/generation/test_graph_supply_pair.py)
exercises the actual overlap consumer on CPU. Neither test establishes
networked checkpoint durability or exact replay on a different GPU.

### Exercise with actual screened input

[The full plan](optimizer-inventory.csv) checked all 1,671 windows in 252
chains at both the original and revised guard revisions. Each reached
its exact stage total. Presenting the already consumed first window
again failed before staging. No gradients or values were generated in
that inventory check.

For a separate functional check, shorten each of twelve Stage A
windows to 200 real tables and consume their prepared values with two
small CPU networks. A simulated timer requests a checkpoint after six
windows. Finish the run, remove the latest checkpoint from its expected
location, restore its predecessor and regenerate the last six windows
from the [saved order](repeated-windows.csv). The [fixed-step
control](twelve-restart.csv) precomputes the actual numbers of updates
from its tape. The [campaign check](table-restart.csv) instead sets
upper limits before observing the order and uses the table-based clock.

| Task | Tables | Update limit | Actual updates | Replayed tables | Replayed updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classification | 1,584 | 36 | 27 | 792 | 14 |
| Regression | 816 | 24 | 20 | 408 | 10 |

The complete repeated trajectory, model tensors, optimizer moments,
health history and validation scores matched exactly within each drill.
Both campaign heads reached 0.0001, both validated their complete
inventory and the repaired journal passed its integrity check. Neither
drill had a loss or gradient warning. These small networks and short
windows test recovery. They cannot establish learning quality or put
a bound on the risk of a late training failure.
