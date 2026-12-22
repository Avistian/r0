# How to test the changes without contaminating the reference

The [rehearsal](../protocol.md) has one fixed training history. The tests
below use a disposable learner. A timing experiment does not contribute any
examples, functions, checkpoints or validation points to pretraining.
Each check starts from fresh weights and has no path to a promotion decision.
The real development data stay on the operator's computer.

## Question 1. Why did the medium model leave memory unused?

The control inherited the activation model of the paper-size network. This
is a safe starting point when collecting measurements. It is an inefficient
default for a smaller network. Each sample has three distinguishable costs.
The context learner retains a representation of each row. The feature
encoder has work that scales with the number of columns. The grid of hidden
states grows with the product of those two dimensions.

The [medium sizing law](../../../../scripts/rehearsal/next_run/packing.py)
uses these three axes to estimate the allocated peak. Keep a fixed intercept
for weights and workspace. Fit the per-example cost on the observed control
microbatches, then use an allowance by feature width to cover residuals.
Keep the table dimensions exact. Use the smaller of the activation budget
and the number of examples that fit on a staging page. Integer division and
partial groups can leave memory unused. For long tables, a small batch with
checkpointed activations and smaller tiles can be cheaper than storing every
intermediate. Recompute and tile staging incur time even though they do not
increase the useful work numerator.

Do the capacity check on an A100 with both heads. Run a forward pass and
a backward pass and check the gradient norm without an optimizer step.
Record an allocation failure explicitly. A failure or an allocated peak
above 72 GiB prevents this revision from proceeding to a live experiment.
A low peak is safe to measure and still misses the fill target. Check the
timed optimizer steps separately. Include resident input generation and
dispatch overhead in the sweep clock. Use measured model time for a second
MFU number. Check both by reconstructing FLOPs and times from each record.

## Question 2. What changes when the tables get bigger?

Keep source quotas, task types, admission checks and the bounded graph reuse
policy. The three diagnostics each request 10,000 A positions from the
rehearsal address range. Reusing the addresses is deliberate. Changing a
shape can change the accepted attempt and the actual data.

| Arm | Shape distribution | Delivery order |
| --- | --- | --- |
| Current | Original law with a new draw and medium batches | Shuffled phases |
| Shuffled | Larger law | Shuffled phases |
| Gradual | Same proposals as Shuffled | Earlier phases favor smaller shapes |

The [sampler](../../../../scripts/rehearsal/next_run/curriculum.py) chooses a
shape for a microbatch. If it simply drew each group from the desired table
law, shapes with a larger batch capacity would appear too often in training.
For a table probability of p and capacity b, sample full groups in proportion
to p/b. The expected number of tables then scales with b × p/b = p. Start
inside a randomly selected group and truncate at the end of each specialist's
inventory. Finite inventories can fluctuate, especially when b is large.

Change the height distribution **before** applying the correction. The
height projection targets a population mean of 2,000 rows for A, 12,500
for B and 35,000 for C. The B and C proposals can also widen. The comparison of the larger law
and its ordering uses A only. A separate timing sample covers all stages
with the original shape law. Compare actual table-weighted means
in the first 30%, next 30% and final 40%. Ready-first delivery can permute
microbatches within each phase. Keep phase boundaries to retain the intended
ordering, and include the exposed wait in the measurements.

Use three checks on the two larger arms. Compare the sorted list of actual
feature digests, the sorted list of group digests including labels, metadata
and addresses, then the delivered order of those group digests. The first
two should agree and the third should differ. Equal proposals alone do not
establish an equal realized training inventory. Different accumulation windows
or applied learning rates can still confound a learning comparison. These
are throughput tests and provide no basis for ranking final model quality.

## Question 3. What drives the loss peaks?

The [tail investigation](../learning.md) found rare regression targets far
outside the support range. Normalize query targets using only statistics
from the labeled support. Preserve the raw inputs and their hashes. Project
only the training label to the interval from −32 to +32 support standard
deviations. This value is an experimental safeguard. Count how often it
acts and log the largest original distance. Save one exact synthetic example
for a local check when the bound is crossed. Keep all admission checks and
reporting metrics on the original targets.

For a prediction inside that interval, the projection moves each affected
target closer without crossing the prediction. The derivative of the
pinball loss with respect to the prediction stays the same. For an estimate
outside that interval, the derivative can change. Reducing the numerical
loss by clipping is **not evidence of better predictions**. Check quality
on untreated targets before production use.

## Question 4. Which learning rate was applied?

The [schedule comparison](../learning-rate.md) explains the released
TabICLv2 update clock. The diagnostic uses the same three peak rates,
gradient limits and floor with a table clock for each specialist. A stage
transition transfers weights and starts fresh optimizer state. Each timing sample tests one rate schedule from a fresh start. None of
these timing samples establishes that the peaks improve quality. The optimizer waits for at least 64 tables or
the end of the specialist's stream. Large batches can cross the warmup in a
single update. The audit reconstructs the clock from applied batches and
compares every rate, even after ready-first reordering.

## Question 5. How much does 90 / 7 / 3 buy?

The proposal counts **tables**. A short table and a long table each count
once. Their training times can differ by orders of magnitude. Keep the
original conditional shape distributions when changing the stage shares.
This isolates the proposed split from the separate larger-shape experiment.

| Stage | Tables per million | Above 4,096 rows | Above 25,000 rows | Timing sample |
| --- | ---: | ---: | ---: | ---: |
| A | 900,000 | 0 | 0 | 18,000 |
| B | 70,000 | 30,843 | 0 | 1,400 |
| C | 30,000 | 15,537 | 4,939 | 600 |

The [million-table inventory](inventory-1.csv) contains 58,500 Equal-weight
tables in A. The other tables come from Graph SCM. C permits 60,000 rows.
Only 1,030 tables exceed 50,000 rows. The [50M plan](inventory-50.csv) has
its own seeds and window boundaries. Counting these shapes separately
avoids amplifying the effect of a few large draws in a small sample.

Select the [short samples](matched.csv) before training. Try 128 shape
seeds per stage and minimize the root mean square of the relative
differences from one fiftieth of the reference. Give one vote each to
rows, columns, cells, medium model FLOPs and each stage's tail counts
(above 2,048 in A, 10,000 in B, and 25,000 and 50,000 in C). The selected
samples have discrepancies of 2.13%, 1.89% and 7.07%. This choice uses
no generation results or development scores. Each sample has an independent
learner. It can expose throughput and memory issues and cannot tell us how
well one model would transfer between stages.

Estimate dollars in two steps. Scale measured active seconds by the
ratio of useful FLOPs, with the CPU supply estimate as a lower bound.
Then add the measured final review once per stage and charge the other
worker overhead once per planned invocation. Keep the alternative estimate
that scales with the number of tables to illustrate sensitivity. Both
assume the control's performance. A two-minute sweep cannot establish
sustained full-run efficiency or the cost of retries. The paper-size
columns use assumed end-to-end MFU, which already includes overhead.

## Reproduce the offline checks

The commands below do not book compute. Use the environment from the
[protocol](../protocol.md). Plans are recomputed by the package. Inspect
each paid receipt from its own source revision with the matching private
reservation history and local results directory.

```bash
python -m rehearsal.candidate --scale 1 --out inventory-1.csv
python -m rehearsal.candidate --scale 50 --out inventory-50.csv
python -m rehearsal.next_run.match --inventory inventory-1.csv --out matched.csv
python -m rehearsal.candidate --scale 1 --inventory inventory-1.csv \
  --baseline "$verified_summary" --out pricing-1.csv
python -m rehearsal.next_run.launch --mode sweep
python -m rehearsal.next_run.launch --mode split-c
python -m rehearsal.next_run.launch --mode gradual
python -m rehearsal.next_run.evidence --root "$root" --ledgers "$ledgers" --job "$job"
```

The check ledger extends the same cost history as the control. Every
reservation counts, including incomplete checks. An interrupted or failed
check cannot promote weights, reopen a reservation or contribute a speed
measurement for a full inventory.
