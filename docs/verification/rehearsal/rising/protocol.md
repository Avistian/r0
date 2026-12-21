# A second million with increasing means

## What the comparison can tell us

Train the same medium pair from the **identical untrained tensors**. Change the
curriculum and the training implementation together. The comparison answers
whether the second recipe as a whole deserves another test. It cannot
identify the effect of ordering, stage durations, optimizer settings or
memory use individually. Keep the [control](../protocol.md) intact.

Compare at the same amount of **applied data**. The batcher changes the
number of optimizer updates. Also compare at each stage exit, reporting
how many tables the model has seen by then. Never substitute a later
checkpoint if an earlier one does better. There is one training seed for
each recipe. A confidence interval over datasets cannot establish
reproducibility over new training seeds.

## Plan before the first generator request

Use 900,000, 70,000 and 30,000 tables for A, B and C. Keep exactly
58,500 Equal-weight positions in A and the same conditional source and
task quotas. All of B and C use Graph SCM. The source fractions across
the entire million change when A changes length. Reuse up to four
disjoint draws per eligible fitted graph. Continue reporting accepted
functions, additional draws, distinct feature matrices and refusals.

Reuse the protected rehearsal address range deliberately. New window
boundaries and shapes can change which proposals are accepted. Measure
shared addresses separately from identical features. Never add these
runs together as training for one model. Keep the production range
untouched.

| Stage | Windows | Context ceiling in training | Proposed mean rows | Proposed mean predictors |
| --- | ---: | ---: | ---: | ---: |
| A | 24 | 4,096 | 575 → 1,225 | 25 → 35 |
| B | 30 | 25,000 | 4,300 → 7,550 | 35 → 38 |
| C | 26 | 60,000 | 8,500 → 15,750 | 38 → 44 |

An earlier proposal started A at 21 columns and ended it at 29. Its finite
mean of 24.9 fell below the control’s 29.1. Before training, we also
computed a wider series. It preserved the increasing height schedule,
raised the A mean to 29.9 and still fit the reservation limit. The wider
series above is the one selected. No labels or development results entered
that choice.

The [sampler](../../../../scripts/rehearsal/rising.py) chooses an expected
height and width at each window's midpoint, measured in tables. The
window remains shuffled. There is no rule that the next batch has to
be larger than the last. For a discrete starting distribution p(x),
set q(x) proportional to p(x) exp(βx). Find β by bisection to hit the
target mean. This gives the smallest relative entropy from p subject
to that mean. Every originally possible size keeps positive mass.

Use the [capacity correction](../followup/design.md) before sampling
whole groups. Within each window and specialist make eight independent
shape proposals. Minimize the sum of squared relative deviations in
rows, predictors and cells, weighting cells by 0.3. Record the chosen
indices. This uses shape statistics alone. It does not inspect labels,
acceptance, wall time or downstream predictions. The finite distribution
will differ from the tilted law, especially for the shortest windows.
The qualification tensors at exactly 512 columns stay outside the count.

## Implementation and safety checks

* Keep the same A100, a maximum of 64 CPU cores, live masked synthetic
  generation, one to four draws, input digests and complete-window restore.
  Size batches for the medium network. Measure model-only, active and
  whole-worker MFU, as well as exposed transfer, supply wait, device peaks,
  fill and host memory. Retain the 72 GiB allocation ceiling.
* Start with the [three published peaks](../learning-rate.md) and a 1%
  ramp. For the fourth run, limit large A regression steps as described
  below. Keep the cosine to 0.0000001. Count applied tables
  for each specialist. Accumulate at least 64 before an update unless the window
  ends. Preserve moments across a resume within the stage and start fresh
  optimizer state on transfer. Hold the clipping limits at 10, 10 and 1.
* Calculate training regression targets in double precision using only
  support statistics and bound them at ±32 support standard deviations.
  Store the raw tail summary and the worst synthetic example exceeding the
  bound in private storage. This changes the training objective. A lower
  displayed training loss on its own is insufficient evidence of learning.
  All validation targets retain their original values.
* Keep the same synthetic and local validation gates. A stopped checkpoint
  must stay separate. A failed performance criterion blocks production
  readiness even if all updates complete. Use a separate volume and a
  separate $150 maximum reservation total. Before booking, seal the earlier
  ledger. Count every submitted invocation at its full ceiling.

## Why there is a second start

The first rising schedule stopped after 66,482 distinct inputs. Only the
50,000-table boundary had a complete checkpoint. The gradient trajectory
changed rapidly around regression update 70. Two applied steps, 72 and 74,
had pre-clip norms of 1.639 and 1.724 against limits of 0.757 and 0.769.
Their losses were both 0.327. The next update triggered the third flag
within five steps. Its 386 pending tables received no credit. The event
log recorded the stop without the third measurement, so its exact cause
could be either loss or gradient. The revised error records both values
and both limits before returning.

A 1% ramp in tables has a variable length in updates. In the first 10,000
tables the new batcher delivered nine regression steps and reached peak
rate on the eighth. The original control reached it on the 21st. A quick
rise in gradient norms also occurred in the control. This evidence does
not isolate the warmup as the cause or establish that the model diverged.

The new design changes only A regression. Halve the peak and lengthen
the ramp to approximately 24,000 regression tables. The initial slope
is one sixteenth of the original. This is a conservative test of the
timing hypothesis. Leave the norm clip, raw alarm readings, numerical
stop, synthetic checks and development gates in place. Do not select
rates on development scores.

Start both specialists from the original random parameters, with empty
optimizer states, the same source range and identical shape inventories.
The stopped trajectory gets zero credit toward the revised million. Keep
the previous receipts, including their 50,164 fitted graphs, 12,024
additional draws and 4,294 Equal-weight inputs. Charge the complete
$6.04559264 reservation against the same $150 allowance, leaving at most
$143.95440736. Separate the ledgers, working directories and volumes.

## Second stop and the third schedule

The 8% ramp delayed the alarm. This run applied 128,309 distinct tables
and committed 90,000 to complete windows. The journal contains 97,208
fitted graphs, 22,748 extra disjoint draws and 8,353 Equal-weight tables.
The next 72 regression tables never reached the optimizer. At steps
140, 142 and 144, gradient norms of 2.123, 1.861 and 1.467 exceeded
limits of 0.990, 1.027 and 1.071. The last loss was 0.337, below its
limit of 0.702. Counting only losses would have missed the stop.

We copied each frozen model into a CPU process and averaged gradients
on the same prefix of 256 synthetic linear regression tasks with 128 rows
and six features. There were no optimizer updates. At batch sizes 16
and 256 the second stopped model had gradient norms of 1.660 and 1.517.
Its earlier 90k checkpoint measured 0.108 and 0.113. This change persists
on a fixed input distribution. Increasing the batch alone looks unlikely
to solve it. This small stress test cannot establish a unique cause.

The third run starts at zero from the original random parameters. After
selecting all shapes, split large A regression groups into nearly equal
parts and shuffle. Limit a part to 32 tables before position 250,000,
64 up to 490,000 and 128 up to 730,000. Then return to full capacity.
This limits how far a single update can advance the table clock. For
example the first phase usually accumulates 64–95 tables per update.
It costs some memory utilization. Keep the exact shape and role at each
slot. Classification, B and C retain their full dynamic capacities.

Raise the regression learning rate linearly over 99,990 regression
tables in A, then follow the existing cosine. Preserve all alarm
thresholds and stage gates. Neither stopped run contributes any
training credit. Retain the full $12.09118528 reserved for their four
jobs. The fresh ledger can reserve at most $137.90881472.

## Third stop and the fourth schedule

The third attempt applied 107,483 tables. It saved through 90,000.
A further 61 tables in two microbatches appeared in the journal. With
28 more in the blocked microbatch, 89 tables were pending when the
learner refused regression update 409. It measured loss 0.3542 against
a limit of 0.7002. The raw gradient norm of 1.0314 exceeded 0.9902,
following norms of 1.3112 and 1.3226. The smaller batches and much longer
warm-up failed to prevent the transition. A longer warm-up also delays
learning in the available budget.

The 90k snapshot and the last frozen weights gave gradient norms of
0.102 and 1.705 on the same 48 small synthetic linear problems. Negating
both support and query labels gave 1.252 at the stop. The original and
sign-reversed gradient vectors had cosine similarity 0.997. Both
orientations pushed in essentially the same direction. Inspecting the
weights showed a shift from the quantile head to the learned row tokens
and the column and row encoders. This test isolates a weight-dependent
sensitivity on one simple problem family. It cannot identify a unique
cause of instability on the live mix.

The fourth run starts from the original random parameters, with full
training on live inputs. Keep the frozen dimensions and roles for every
slot. Limit early microbatches **after** drawing shapes to give both
specialists update counts closer to the control. Use maxima of 160 tables
before 250k, 256 before 490k and 512 before 730k. Thereafter use the full
dynamic capacity. Keep the 64-table accumulation rule throughout.

Restore the 1% ramp and 0.0008 A peak. Muon approximately normalizes
the direction of each matrix update. Clipping a raw gradient alone may
have little effect on how far the weights move. For A regression only,
scale the scheduled rate after checking the original loss and raw gradient
norm g. Use the fraction t of that specialist’s tables applied including
the proposed update. Let w equal 1 through t = 0.10, decline linearly to
zero at 0.25, then stay zero. Multiply the rate by
`(0.16 / max(0.16, w × g))²`. A norm of 0.32 at t = 0.10 therefore
reduces the displacement to a quarter of its scheduled value. The
0.16 scale is close to the initial measured norm. This is a new optimizer
hypothesis. It does not redefine the alarms. Keep the unmodified raw
norm and applied rate in the journal, recompute the expected rate on
replay and report how often the multiplier applied.

All three stops retain their six full reservations of $18.05217992 in
total. The fourth ledger can reserve at most $131.94782008. No stopped
models, gradients or table counts carry over. The same 48 local
development datasets support monitoring and comparison only.

## How to read the evaluation

The common curve uses the 48 development datasets, both frozen splits,
128 query rows and at most 4,096 labels. Use 0, 50k, 650k, 890k, 981.2k,
997.6k and 1M as common anchors. Compute differences within a dataset,
combine both splits, then resample whole datasets within task 10,000
times with a fixed seed. The primary metric is the macro relative loss
defined in the control. Lower is better. Inspect log loss, normalized
accuracy, ROC AUC, RMSE, R² and skill separately. Also check the number of
splits with one predicted class, minority recall, and the number of
defined minority contrasts. A single predicted class can be correct for
a highly imbalanced problem and is a diagnostic rather than a verdict.

Skill compares the model error to the context-only constant on the same
queries. Divide the improvement by the sum of both errors. Use the summed
multiclass Brier score for classification and RMSE for regression. Higher
is better. These new readings use different query sets from the original
15k architecture leaderboard. Compare to the previous model by
rescoring its frozen weights on this grid.

At the three exits distinguish a change of weights from a change of
available context with the full transfer grid. Report both the overall
panel and the subset that actually reaches each limit. Keep the 71-table
D16 reporting panel and issue #25 sealed throughout. The real development
datasets remain local. The training archive excludes the real-data
evaluator and the supplementary scorecard.
