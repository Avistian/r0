# At 15,000 updates keep A as the reference

**The extra 5,000 updates helped all three models.** They also narrowed
the lead of C1 over the TabICL-like control from 0.00233 to 0.00074.
Neither challenger met the [promotion rule](../extension-plan.md).
Stop this comparison here. Retain C1 for a separate experiment on the
cost of processing wide tables. B offered no consistent accuracy or
speed advantage. C2 had already failed the [small screen](../README.md).

| Medium layout | 10,000 | 12,500 | 15,000 | Gain from 10k | Paired 95% interval for gain |
|---|---:|---:|---:|---:|---:|
| A · TabICL-like | 0.33874 | 0.34290 | 0.34445 | +0.00571 | [+0.00281, +0.00907] |
| B · Interleaved attention | 0.33983 | 0.34193 | 0.34247 | +0.00264 | [+0.00069, +0.00514] |
| C1 · Latent rows | 0.34107 | 0.34319 | **0.34518** | +0.00411 | [+0.00203, +0.00630] |

These [scores](progress.json) and [paired changes](changes.json)
use the same 48 local development datasets and one prediction per
query. Each model saw 40,837 queries. Higher Skill means lower error.
Take the error of a context-only constant minus the model error and
divide by their sum. Error means Brier score for classification and
RMSE for regression. Average both seeds within each dataset. Average
datasets separately within binary (29), multiclass (7) and regression
(12). Each task contributes a third of the score.

The models continued from their own [10k weights](../medium/README.md)
with a fresh optimizer and a lower peak learning rate. Four views
per update consumed the same 20,000 [fresh views](../extension-data.md)
for each layout and seed. All 51 quotas of the frozen #367 recipe
matched. The realized distribution of widths changed. The gain
measures the effect of this entire continuation. More steps, more
examples and the schedule restart are confounded.

The [cost reconciliation](../extended-verification.md#one-authorization-covers-both-medium-experiments)
shows $6.43 posted for the continuation and $17.32 across the two
medium experiments. The gross guard counted $43.19 against $50.
These are provisional provider amounts.

## How strong is the evidence for changing models?

| Difference at 15k | Average | Seed 36701 | Seed 36702 | Paired 95% interval | Adjusted 98.75% interval |
|---|---:|---:|---:|---:|---:|
| B − A | −0.00198 | −0.00012 | −0.00384 | [−0.00698, +0.00238] | [−0.00828, +0.00338] |
| C1 − A | +0.00074 | +0.00257 | −0.00109 | [−0.00543, +0.00976] | [−0.00643, +0.01274] |

The [decision](decision.json) uses the final checkpoint only. The
10,000 bootstrap replicates resample datasets within each task,
preserving seeds and models together. The adjustment allows for two
challengers at two medium endpoints. It cannot remove repeated use
of this development panel. The interval for C1 still permits a gain
above 0.01. **An inconclusive result does not establish equivalence.**
Two seeds give little information about training variability.

| Difference at 15k | Binary | Multiclass | Regression | Worst peak at 10,240 × 512 |
|---|---:|---:|---:|---:|
| B − A | +0.00301 | −0.00340 | −0.00554 | 9.95 GiB for B |
| C1 − A | +0.00093 | +0.00266 | −0.00138 | 5.97 GiB for C1 |

Both challengers passed the −0.02 minimum for each task and the
[64 GiB limit](hardware.csv). Both missed the +0.01 average gain,
the requirement to improve on **both** seeds and the positive lower
bound of the adjusted interval.

**Test the influence of a single table.** Recalculate the task means
after dropping each dataset in turn. Removing multiclass dataset 3
changes C1's lead from +0.00074 to −0.00333. Removing dataset 46
increases it to +0.00220. C1 beats A on both seeds on only 10 of 48
datasets. The sign differs between seeds on 25. B stays behind A
for every omission. Each multiclass dataset has over four times the
weight of a binary dataset in this score. The [student exercise](../../issue367/tabicl/course/continuation.md)
lets readers reproduce this effect with the [opening](errors-0.csv)
and [closing](errors-5000.csv) tables.

![Final task differences with uncertainty](effects.svg)

## A healthy regression head can still miss a rare class

All six models used the association between labels and features in
[GPU BF16](confirmation.json) and [CPU FP32](cpu-confirmation.json).
The signal survived dropping every monitor table with a repeated
context feature vector among its queries. None of the 72 real
regression dataset–model pairs [collapsed](spread.csv) at 10k,
12.5k or 15k. The smallest final ratio of prediction spread to target
spread was 0.424. The failure threshold was 0.001.

On the 16 imbalanced binary datasets, the minority share averaged
9.57%. The table averages datasets and seeds equally. The last column
counts dataset–seed pairs with zero true positives at the default
cutoff out of 32. FPR is the share of actual negatives called positive.

| Layout | ROC AUC | Average precision | Default recall | Default FPR | Context recall | Context FPR | No hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.790 | 0.377 | 14.61% | 0.89% | 83.13% | 41.08% | 13 |
| B | 0.791 | 0.388 | 16.09% | 0.96% | 83.21% | 39.65% | 12 |
| C1 | 0.790 | 0.375 | 14.94% | 0.91% | 83.54% | 41.16% | 10 |

The [default decisions](minority.csv) miss most minority examples.
Calling a positive when its probability exceeds the minority
fraction in the context [raises recall](thresholds.csv) at a
substantial cost in false alarms. Under this rule all 96 pairs
have at least one hit. Neither observation chooses a threshold for
a deployment. That requires an application-specific cost for each
kind of mistake and separate calibration data. The experiment kept
the original scores, model settings and prior.

The [probability and interval checks](metrics.json) include mean
binary log loss of 0.324–0.325 and regression coverage of 91.98–92.33%
for nominal 90% intervals. See [classification calibration](calibration.svg)
and [regression residuals](residuals.svg).

### Could exact matches or the other queries explain the scores?

Removing the 2,390 queries that matched a context feature vector
left 38,447. On these [remaining queries](unseen-dev.json), Skill was
0.33588 for A, 0.33505 for B and 0.33706 for C1. All three still
improved from 10k. In [18 query isolation checks](isolation.csv),
erasing other queries left the retained prediction unchanged.
Removing the other queries changed the raw output by at most
0.00000525. These checks cover specific inputs and the tested
numerical precision.

## What to do next

1. **Keep the reference and the frozen prior.** The best observed mean
   trails the [released TabICLv2 predictor](../../issue367/tabicl/released.md)
   by 0.08707 Skill and the earlier [wider r0 model](../../issue367/tabicl/context-replay.md)
   by 0.00393. These comparisons use historical results with different
   model sizes, training and preprocessing. Nothing here establishes
   parity with a released model.
2. **Measure A and C1 on the same worker.** At 60,000 × 512, one
   [capacity measurement](boundaries.json) per head averaged 8.253 s
   for A and 6.706 s for C1, with a peak of 34.28 GiB for each.
   C1's 18.8% shorter time warrants repeated, order-balanced trials
   with identical packing and the actual feeder. The short-view
   workers had large timing differences. Pooled MFU was only
   0.61–0.62% in that training loop.
3. **Keep the decision separate from operational checks.** See the
   [worker and validation record](../extended-verification.md), the
   [trained-control timing study](../review-timing.md) and the
   [reproduction guide](../extension-replay.md). Neither the 71-table
   D16 panel nor #25 took part. No production training or held-out
   reporting run follows automatically from this result.
