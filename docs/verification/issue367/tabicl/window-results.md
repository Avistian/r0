# A from-scratch reference for mixture experiments

**Start comparing mixtures with the 10,000-step learner.** Both seeds
beat matched linear and five-neighbor predictions on real development
datasets. They also depend strongly on the context labels on independent
synthetic data. They still trail a boosted tree and the released TabICLv2
on the real data. We have no Mitra result.

[Development results](paper-v2-10000-real-10000.json) ·
[Error breakdown](scale-errors-10000.json) ·
[Readiness checks](readiness-10000.json) ·
[Screening plan](screen-plan.md) · [Local replay](replay-windows.md)

## Learning on the same 48 development datasets

Skill is `(constant loss − model loss) / (constant loss + model loss)`.
Zero matches the context-only mean or class frequencies. Each score is
the average of three task means, using Brier loss for classification
and RMSE for regression. All predictions use the same 40,837 held-out
development queries. A and B have different initializations and training
orders. Each model produces its own predictions. Only synthetic examples
contribute to gradient updates.

| Global updates | Synthetic validation A | Synthetic validation B | Real development A | Real development B |
|---:|---:|---:|---:|---:|
| 0 | −.03553 | −.03727 | −.1478 | −.1685 |
| 2,500 | .37401 | .38244 | .2913 | .2740 |
| 5,000 | .41331 | .41579 | .3078 | .3142 |
| 7,500 | .44367 | .44310 | .3377 | .3410 |
| 10,000 | .44708 | .45039 | .3428 | .3432 |

The synthetic column averages all 12 combinations of task and generator
equally on the fixed 96-table monitor. The real scores at step zero reuse
[verified identical starting weights](paper-real-2500.json). The average
real gain between steps 2,500 and 10,000 of these runs is **.06038** with
a paired 95% interval [.03819, .08683]. From 7,500 to 10,000 it is
.00363 [.00061, .00708]. The learning rate decays to zero over this run.
The smaller final gain alone cannot establish a scaling limit.

The [separate short experiment](from-scratch.md) ended at 2,500. Its
learning rate had already decayed at that point. The longer schedule
also replaces 213 and 229 physical tables to satisfy all four context
checks. The comparison with that earlier endpoint is +.04743
[.03076, .06706]. It includes both changes.

## How strong is the final learner?

| Predictor | Binary (29) | Multiclass (7) | Regression (12) | Mean |
|---|---:|---:|---:|---:|
| 5-NN | .0992 | .3650 | .2840 | .2494 |
| Linear | .1540 | .4773 | .2466 | .2926 |
| Fresh, 10,000 steps, A | .1626 | .5247 | .3410 | .3428 |
| Fresh, 10,000 steps, B | .1598 | .5175 | .3524 | .3432 |
| Diagnostic boosted tree | .1908 | .5570 | .3896 | .3791 |
| [Released TabICLv2, single view](released.md) | .2428 | .6150 | .4389 | .4323 |

| Final learner compared with | Mean gain | Paired 95% interval | Dataset wins A / B |
|---|---:|---:|---:|
| Linear | +.05037 | [.02686, .07491] | 31 / 29 |
| 5-NN | +.09363 | [.06136, .13156] | 44 / 45 |
| Boosted tree | −.03612 | [−.05298, −.02140] | 16 / 15 |
| Released TabICLv2 | −.08924 | [−.11495, −.06602] | 3 / 3 |

The binary gain over linear is only .00724, compared with .04377 for
multiclass and .10009 for regression. Mean binary AUC is .8030 and .7993,
falling to .7839 and .7743 across the 16 datasets whose context minority
share is below 20%. Regression predictions have about 79.5% of the target
standard deviation on average. The [error analysis](paper_errors.py)
checks the decomposition against each saved squared error.
An [upper bound for changing the mean and scale](loss-bound.md) gives
.3474 on this panel, just .0044 higher than the original predictions.

Each interval uses 10,000 paired resamples of whole datasets within task.
It averages seed differences on each dataset before resampling. With just
seven multiclass datasets and repeated use of this panel, these are
development estimates conditional on the observed seeds. Six tree results
use grouped categories. The primary #367 comparison remains unavailable.

## What does that mean for a prediction?

On the 29 binary datasets the mean accuracy gap to released TabICLv2
is about two percentage points. The multiclass gap is 3.3 points.
The [companion scores](development-control.json) average each metric
over datasets in its task. Lower Brier and log loss are better.

| Model | Binary accuracy | Binary Brier | Binary log loss | Multiclass accuracy | Multiclass Brier | Multiclass log loss | 90% regression interval coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh A | 85.59% | .20265 | .32836 | 87.60% | .17980 | .33638 | 90.67% |
| Fresh B | 85.55% | .20341 | .32948 | 87.57% | .18146 | .33901 | 91.51% |
| Released | 87.62% | .17802 | .28772 | 90.88% | .13755 | .26571 | 90.33% |

Coverage describes how often the nominal interval contains the target.
Wide intervals can also achieve high coverage. Raw RMSE mixes different
target units, so the file includes it for inspection only.

Ranking the six predictors by loss on each dataset gives mean ranks
of 1.13 for released TabICLv2, 2.68 for the tree, 3.09 for the fresh
learner, 3.71 for linear, 4.78 for 5-NN and 5.61 for the constant.
Lower ranks are better. This statistic gives every dataset equal weight,
so the 29 binary datasets have more influence than in the main score.
Each fresh seed enters a separate ranking against the same five controls.

## Are context labels useful?

The independent [mechanism panel](evaluation-mix.md) crosses three tasks
with eight relationships and eight draws each. Permuting context labels
retains their frequency but breaks their relationship to the inputs.
It drops skill from .4455 to −.0115 on A and .4726 to −.0119 on B.
The true labels help on 184 and 182 of the 192 tables. The mean paired
gain of .47071 has a 95% interval [.45812, .48318] resampling within
each task and mechanism. Eight-level lookup averages .8360. With 320
levels, the same test scores −.0055 despite every query level appearing
in context.

These results meet the [three predeclared development checks](screen-plan.md).
They allow a pilot comparison under one model and example budget.
The protected confirmation panel stays unused.

## What exactly ran?

Two independent classification and regression predictors have 56,097,233
parameters in total. The [short-run settings](from-scratch.md) carry over,
with a 10,000-step cosine schedule, four disjoint views per synthetic
table and batches of four. Each seed uses 10,000 distinct physical sources
in equal proportions. The [A](paper-v2-10000-a-windows.json) and
[B](paper-v2-10000-b-windows.json) input audits verify all 40,000 examples
and all 10,240,000 query targets per seed. Every physical row has exactly
one role. Each view contains 768 context and 256 query rows. The
classification and regression optimizers took 9,816 and 8,428 steps
on A, 9,812 and 8,424 on B.

The [A](paper-v2-10000-a-learning-10000.json) and
[B](paper-v2-10000-b-learning-10000.json) histories bind the original
source revisions, checkpoint parents, reservations and CPU validation
replays. Every 2,500-step export was rechecked on 64 ordinary and 96
balanced synthetic tables. A recovered after steps 2,000 and 9,000.
It also had a rejected submission before a remote call was created.
B completed in four segments. The ledger reserved $13.89635 and $7.94077
including interruptions and the rejection. These are modeled reservations.
Peak allocation on completed segments ranged from 7.65 to 9.15 GiB.
Incomplete segments lack full timing and peak records.
