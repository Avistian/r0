# Validation during training

Frozen on 21 December before measuring the new development splits
or starting the [continuation](extension-plan.md). The frozen training
recipe, model membership and architecture decision do not change.
The new measurements are for detecting regressions. Use no result to
change the prior, select a checkpoint to substitute in the comparison
or tune a decision threshold. Keep the 71-table D16 reporting set and
the #25 evaluation out of every monitoring path. They remain reserved
for a single final evaluation outside this study.

## Three different clocks

1. A fixed synthetic panel runs every 1,000 optimizer updates,
   including a baseline and the end. Use 256 problems across binary,
   multiclass and regression, at 1,024, 4,096, 10,240 and 60,000
   total rows. Spend more of the sample on short problems. Measure
   the cost. Check finite outputs, errors, spread and the same panel
   identity each time. This complements the independent 96-table
   medium health intervention and the production training loss alarms.
   A fixed probe can reveal a change in learning. Confirm input drift
   separately from source, schedule and batch receipts.
2. Score the same nine local development datasets every 5,000 updates
   and at the opening. Use the smallest, middle and largest by row
   count per task among tables with at most 64 predictors, breaking
   ties by the fixed descriptor ID. Each of two splits uses a maximum
   of 2,048 labeled rows, plus 128 different query rows. Measure log
   loss and accuracy above uniform guessing divided by the remaining
   headroom, or RMSE and R². For the loss alarm, divide each log loss
   or RMSE by the error of the corresponding context-only constant.
   Average splits within dataset, datasets within task and then tasks
   equally. Stop on two consecutive strict increases. A tie or a
   decrease resets the streak. A missing, changed or nonfinite
   measurement cannot pass. Record the time separately.
3. At each actual production boundary evaluate the full 48 twice per
   model, using the same two splits and 4,096, 10,000 and 60,000
   labeled rows respectively for A, B and C. Use all available
   non-query rows if a dataset is smaller. Report those shorter cases
   separately. Compare the stage endpoint and stage entry on the same
   full grid. Block progression on worse aggregate relative loss,
   incomplete coverage or a failed training safeguard. Preserve
   checkpoint identity. Require an explicit recovery choice, with
   no automatic retraining, fallback substitution or extra charge.

For the paired production trainer, count completed optimizer updates
across the two specialists. For #35 count the joint update. Each step
can touch both specialists. The 15k extension is one architecture
experiment, with no transition between production curriculum stages.
Apply the new fast rule retrospectively to its saved 0, 5k and 10k
checkpoints and to 15k before considering any subsequent run. The two
real-data splits never enter training or the accelerator archive.
The predeclared per-dataset metrics still decide the ranking. A safety
failure suspends the comparison.

## Reproducible membership

The local evaluator authenticates the 48 descriptors and source bytes
before reading any Parquet contents. Query membership comes from the
first two disjoint 128-row blocks of a row permutation keyed by
`[35081, dataset]`. For each split use the first available rows of the
remaining permutation keyed by `[35082, dataset, split]`. The prefix
grows as the context cap increases. Within either split, queries and
labeled rows are disjoint. A query can occur in the other split's
context. No learning or adaptation takes place on either split.

The local prediction packer admits up to 60,000 labeled rows and 128
additional queries. Training retains its existing bound of 60,000
total rows. The intermediate stage's 10,000-row evaluation cap and the
25,000-row stage B training ceiling answer different questions.

## Retention and overhead

Keep the last three recovery checkpoints. Keep the latest three
development snapshots and the lowest fast-loss snapshot, with earlier
steps winning ties. The best development snapshot is for inspection or
an explicit rollback. Never rank architectures by the best score seen
during a run. Include the panel identity and history in recovery checks.

Report the cost of making a synthetic pass and the time spent waiting
for local development checks separately. The hoped-for 1–2% overhead
is a hypothesis. A cached local CPU replay does not establish a GPU
overhead bound.

## Correction before accelerator testing

The first CPU fixture accepted a 45,000 / 15,000 support / query split
at 60k. A new width-512 FLOP test exposed a mismatch with the training
contract, which caps queries at 12,000. The second version of the
synthetic probe uses the same context-size function as training.
At 60k both the synthetic monitor and the wide capacity test use
48,000 labeled rows and 12,000 queries. The other shapes keep three
quarters labeled. Recompute the synthetic checksum, rerun the CPU
fixture and discard the earlier synthetic timings for this comparison.
The local real-data review still uses up to 60,000 context rows and
128 queries, with its own separate evaluation packer.
