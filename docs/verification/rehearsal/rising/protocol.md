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
* Apply the [three published peaks](../learning-rate.md) with an exact
  1% ramp and a cosine to 0.0000001. Count the applied tables for each
  specialist. Accumulate at least 64 before an update unless the window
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
