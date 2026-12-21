# Reading the architecture results

The lead changed hands, and it was small. The interleaved model (B)
finished 0.00077 Skill ahead of the control (A). Its mean effect
was negative under seed 36701 and positive under seed 36702. Latent
rows (C1) also changed sign. Compressed context (C2) lost ground in
every task type. The [decision](small/decision.json) retains A, B and
C1 for another scale. **No challenger earned promotion.**

## Did the models actually learn?

[Progress](small/progress.json) measures the same 48 local datasets
at all three checkpoints. Each entry averages paired seeds. Selection
uses only the final column. Values below zero mean the context-only
constant has less error.

| Arm | Step 0 | Step 2,500 | Step 5,000 |
|---|---:|---:|---:|
| A · TabICL-like | −0.15678 | 0.27479 | 0.30458 |
| B · Interleaved | −0.15601 | 0.27422 | 0.30534 |
| C1 · Latent rows | −0.15403 | 0.26478 | 0.30186 |
| C2 · Compressed context | −0.15658 | 0.23830 | 0.28053 |

Follow A at seed 36701 in [the loss log](small/losses.csv). Over
successive 500-update windows ending at steps 500, 2,500 and 5,000,
its cross entropy went 1.200 → 0.615 → 0.574. Its pinball loss went
0.283 → 0.152 → 0.127. A falling loss alone would have given false
assurance on the [first attempt](diagnostic/README.md).

Three observations support this repair.

1. **The representation changed.** On the same 24 diagnostic
   regression tables, the first control's relative variation among
   queries after the last ICL normalization went from 0.000795
   to 0.556. Variation across all 999 quantile channels went from
   0.000729 to 0.869. The predicted mean's spread rose from 0.00000388
   to 0.847 of the target spread. See [the original values](diagnostic/intervention.csv)
   and [the new ones](small/intervention.csv).
2. **The association with labels matters.** Every model passed on the
   separate confirmation sample. On regression, the mean's RMSE was
   1.00779 using only context targets. All eight fitted models scored
   between 0.50926 and 0.56861. After shuffling labels they scored
   between 1.00520 and 1.01373. These numbers come from the
   [GPU checks](small/confirmation.json). The rows come from familiar
   synthetic functions. Values use context-standardized units.
3. **Variation survived transfer.** Both runs started with 24 of 96
   real regression dataset–model pairs below the 0.001 spread ratio.
   The original run reached 92 of 96 at step 3,750 and 84 of 96 at
   step 7,500. See its [spread history](diagnostic/spread.csv).
   In the repaired run, at both step 2,500 and step 5,000, none
   of 96 real regression dataset–model pairs had prediction spread below
   0.001 of target spread. The smallest final ratio was 0.395. All
   binary and multiclass pairs also exceeded 0.001 on their probability
   variation measure. See [spread by task and seed](small/spread.csv).
   Predicting different values does not guarantee accurate predictions.
   The paired errors below measure accuracy directly.

For each check, take the smallest improvement across the eight trained
models. A positive first number means lower error than a constant.
A positive second number means shuffling hurt. Spread is the minimum
of each model's median across the sampled tables.

| Task | GPU gain vs constant | GPU shuffle penalty | GPU spread | CPU gain vs constant | CPU shuffle penalty | CPU spread |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 0.11662 | 0.12163 | 0.14063 | 0.11674 | 0.12169 | 0.14044 |
| Multiclass | 0.26842 | 0.28621 | 0.47897 | 0.26836 | 0.28612 | 0.47839 |
| Regression | 0.43918 | 0.43659 | 0.78978 | 0.43889 | 0.43654 | 0.79002 |

[CPU evaluation](small/cpu-confirmation.json) loads the exact training
weights and runs FP32. Across the 24 task–model combinations, its mean
error differed from GPU BF16 by at most 0.000355. The maximum difference
in median spread was 0.001363. The [repair plan](repair-plan.md)
specifies the minimum acceptable margin and spread for each task.

## What counts as an improvement?

Compare each model with a constant that uses context label frequencies
or the context mean. For classification the error is the multiclass
Brier score, summing over classes for each prediction before taking the
mean. For regression it is RMSE in the target's units.

```text
Skill = (constant error − model error) / (constant error + model error)
```

Set Skill to zero if both errors vanish. Pair the same dataset and seed
before subtracting A. First average within each task, then give binary,
multiclass and regression equal weight. Average the two seeds. This
prevents the 29 binary datasets from drowning out seven multiclass and
12 regression datasets. It also explains why the change in mean Brier
can have a different sign from the change in mean Skill.

| Arm | Binary Skill | Multiclass Skill | Regression Skill | Seed 36701 overall | Seed 36702 overall |
|---|---:|---:|---:|---:|---:|
| A | 0.15482 | 0.46362 | 0.29528 | 0.30962 | 0.29953 |
| B | 0.15843 | 0.46225 | 0.29535 | 0.30929 | 0.30140 |
| C1 | 0.15464 | 0.46141 | 0.28955 | 0.30286 | 0.30087 |
| C2 | 0.14623 | 0.42762 | 0.26772 | 0.28413 | 0.27692 |

The [plan](plan.md) requires a mean gain of at least 0.01 over A,
no loss worse than 0.02 in any task type, and at most 64 GiB allocated
at 10,240 × 512 for training and prediction. B and C1 miss the gain
threshold. C2 also violates the task floor on multiclass (−0.03599)
and regression (−0.02756). The largest measured peak was 5.83 GiB.

| Change vs A | Seed 36701 | Seed 36702 | Datasets won on both seeds | Opposite signs on the two seeds | Family-adjusted interval |
|---|---:|---:|---:|---:|---:|
| B | −0.00033 | +0.00187 | 15/48 | 21/48 | [−0.00603, +0.00758] |
| C1 | −0.00676 | +0.00134 | 14/48 | 17/48 | [−0.00767, +0.00259] |
| C2 | −0.02548 | −0.02261 | 5/48 | 7/48 | [−0.04136, −0.01354] |

The [paired bootstrap](../../../scripts/architecture35/rank.py) resamples
datasets within task type 10,000 times with seed 36709. The two
training seeds stay together. The [figure](small/effects.svg) shows
unadjusted 95% intervals. The table uses 98⅓% intervals for the three
overall contrasts, applying Bonferroni to a 5% family error rate.
Neither method measures full training-seed or new-mixture uncertainty.

As a [sensitivity check](reproduce.md#recalculate-sensitivity-with-only-standard-python),
remove each dataset once and recompute the three task means.
B's overall effect ranges from −0.00074 to +0.00239.
C1 ranges from −0.00428 to −0.00175. C2 ranges from −0.02546 to
−0.01794. No such omission changes the promotion decision.

## Which datasets drive the difference?

The [paired error table](small/errors-5000.csv) contains dataset-level
errors for both seeds. The slices below give every included dataset
equal weight, so they do not have the same weighting as overall Skill.
An observation can enter several slices. Context and class counts,
and the leave-one-out check above, are exploratory.

| Slice | Datasets | B − A | C1 − A | C2 − A |
|---|---:|---:|---:|---:|
| More than 64 features | 7 | +0.01226 | +0.00129 | −0.01535 |
| Contains categorical features | 33 | +0.00017 | −0.00199 | −0.01776 |
| All numeric | 15 | +0.00601 | −0.00160 | −0.01638 |
| Contains missing values | 11 | +0.00737 | +0.00415 | −0.01358 |
| Imbalanced binary | 16 | +0.00423 | +0.00184 | −0.01228 |
| Other binary | 13 | +0.00285 | −0.00268 | −0.00405 |
| At most 768 context rows | 8 | −0.00374 | −0.00460 | −0.02340 |
| 769–1,536 context rows | 11 | +0.00804 | −0.00263 | −0.01641 |
| 3,072 context rows | 29 | +0.00129 | −0.00083 | −0.01600 |
| Three to five classes | 6 | −0.00056 | −0.00221 | −0.03873 |
| Eight classes | 1 | −0.00622 | −0.00220 | −0.01956 |

B's positive result on seven wide datasets is worth another check.
Dropping row 45 alone changes it to +0.00551. C2's losses already
appear at short context. These slices mix different datasets and task
types. They cannot isolate the effect of adding more context to a
given table. There is only one eight-class problem and no development
test above eight classes.

### Trace the biggest gain and loss

For each dataset, average the two differences from A. Among the three
challengers B has the highest overall mean. These are B's most positive
and most negative dataset effects. Both are imbalanced binary tasks
with 3,072 context and 1,024 query rows. The [trace](small/traces.json)
sums squared errors directly from the saved private predictions. The
[public replay](reproduce.md) verifies that these sums recover the
reported errors. The last two columns count query rows with lower
and higher squared error under B.

| Row | Seed | A sum | B sum | A Brier | B Brier | B − A Skill | Better | Worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 45 | 36701 | 21.24524 | 19.53069 | 0.02075 | 0.01907 | +0.03902 | 250 | 774 |
| 45 | 36702 | 22.36197 | 19.39403 | 0.02184 | 0.01894 | +0.06641 | 864 | 160 |
| 21 | 36701 | 144.54567 | 143.38625 | 0.14116 | 0.14003 | +0.00375 | 705 | 319 |
| 21 | 36702 | 128.21247 | 147.78748 | 0.12521 | 0.14432 | −0.06535 | 462 | 562 |

For row 45, a 170-feature numeric dataset with missing values, divide
21.24524 by 1,024 to get A's first-seed Brier. With constant error
0.03453848 its Skill is 0.24945. B reaches 0.28847. The magnitude of
improvements on 250 queries offsets smaller losses on the other 774.
Both seeds improve, for a mean effect of **+0.05271**. Row 21 has 19
features including categories. A small initial improvement reverses on
the second seed, giving **−0.03080** on average. These examples were
chosen as extremes and are unsuitable for estimating average benefit.

## Calibration and the minority-class weakness

The [metrics](small/metrics.json) average within each task over datasets
and seeds. ECE is top-label expected calibration error, computed with
15 equal-count bins per dataset. The plot combines a different set of
ten fixed confidence bins. Each dataset and seed first contributes one
unit of mass. This avoids giving larger datasets extra influence.

| Arm | Binary Brier | Accuracy | Log loss | ECE | Multiclass Brier | Accuracy | Log loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.20578 | 0.85339 | 0.33256 | 0.04133 | 0.20355 | 0.85917 | 0.37578 | 0.04442 |
| B | 0.20492 | 0.85593 | 0.33158 | 0.04009 | 0.20284 | 0.85902 | 0.37192 | 0.04505 |
| C1 | 0.20623 | 0.85496 | 0.33300 | 0.04106 | 0.20403 | 0.85655 | 0.37369 | 0.04608 |
| C2 | 0.20832 | 0.85364 | 0.33778 | 0.04469 | 0.21741 | 0.84857 | 0.40057 | 0.04275 |

![Top class confidence against observed accuracy, split by task](small/calibration.svg)

Overall accuracy obscures poor minority recall. Across the 16 imbalanced
binary tasks, the minority label accounts for 9.57% of query rows on
average. The models choose it only 2.53–2.86% of the time. We therefore
also checked the ranking of its probabilities. This [secondary analysis](small/minority.csv)
uses the minority class defined by the context, regardless of the order
of classes or the query balance. No threshold was fitted.

| Arm | ROC AUC, step 0 → final | Final average precision | Minority recall | Majority recall | No minority predictions | No minority hits |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.508 → 0.787 | 0.368 | 0.141 | 0.991 | 12/32 | 12/32 |
| B | 0.501 → 0.786 | 0.377 | 0.150 | 0.990 | 10/32 | 10/32 |
| C1 | 0.504 → 0.784 | 0.366 | 0.146 | 0.991 | 9/32 | 10/32 |
| C2 | 0.499 → 0.774 | 0.354 | 0.127 | 0.991 | 12/32 | 13/32 |

Each denominator of 32 means 16 datasets × two seeds. The models
learn to rank minority examples, yet many scores never exceed the
majority probability. A useful next check would fix a recall or
false-positive target in advance and calibrate using only a split
of the labeled context. Keep that experiment separate from selection.

### Regression errors and uncertainty

| Arm | RMSE / query SD | Coverage of 90% interval | Width / query SD | Residuals within ±0.25 SD |
|---|---:|---:|---:|---:|
| A | 0.56495 | 91.35% | 1.74708 | 47.44% |
| B | 0.56525 | 91.48% | 1.74468 | 47.46% |
| C1 | 0.57186 | 91.01% | 1.71278 | 46.46% |
| C2 | 0.59822 | 89.97% | 1.82134 | 44.59% |

![Standardized regression error by bin](small/residuals.svg)

A, B and C1 have similar coverage. C2 is close to nominal coverage
while giving wider intervals and larger errors. Coverage alone would
miss that tradeoff. The intervals use the 5th and 95th predicted
percentiles. The [plotted values](small/curves.json) use equal dataset
and seed weights. The bins have unequal widths and show probability
mass, so bar height does not represent density.

## What did equal training exposure cost?

Each cell used the same 20,000 views. In the first seed, 4,935 updates
included classification and 3,991 included regression. The second seed
had 4,936 and 4,006 respectively. A mixed update trains both specialists.
The [run table](small/training.csv) includes each call's hardware,
timings, peak allocation and resource flags.

The training hours and modeled worker cost here total **both seeds**.
Work per seed is three times the executed forward matrix FLOPs, in
10¹⁵ operations. Rates list seed 36701 first. A view is a 1,024-row
training example from the frozen cache. The GPU already holds the
shared input cache. These peaks include that cache.

| Arm | Work per seed | Train hours | Worker USD | Views/s | MFU | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.6125 | 0.494 | 1.576 | 30.3 / 17.9 | 0.298% / 0.176% | 6.90 |
| B | 0.6125 | 0.616 | 1.953 | 19.3 / 16.9 | 0.190% / 0.166% | 6.88 |
| C1 | 0.5625 | 0.685 | 2.219 | 19.2 / 14.1 | 0.173% / 0.127% | 6.77 |
| C2 | 0.5347 | 0.505 | 1.610 | 23.8 / 20.5 | 0.204% / 0.176% | 6.91 |

A and B used the same matrix work. The modeled worker cost for B
was 24% higher for an inconclusive change in quality. C1 used about
8% less matrix work, yet took the longest to train on this largely
narrow stream. It saved time on the [10,240 × 512 capacity test](README.md#capacity-and-measured-work).
C2 saved about 13% of matrix work here while losing 0.02405 Skill.
Every challenger had lower MFU than A on both tasks at both capacity
shapes, so kernel efficiency could obscure potential speed gains.

The training jobs include both SXM4 and PCIe A100s. Each layout saw
one of each. The 48-dataset CPU prediction and scoring times also
varied with concurrent jobs. [Snapshot records](small/identities.csv)
retain the timings. There is no cost-matched accuracy trial or
production speed claim. See [the full cost breakdown](costs.md) for
pilot, failures, initial training and billing details.

## How close is this to the reference?

The [historical #367 experiment](../issue367/tabicl/context-replay.md#did-the-selected-recipe-survive-the-corrected-draw)
used the same corrected mixture at paper width. It reached 0.32838
Skill halfway through a 10,000-update schedule and 0.34911 at the
end. The [released TabICLv2 predictor](../issue367/tabicl/released.md)
scored about 0.432 on these development splits. The short small-width
study reaches about 0.305. **Fixing collapse restored learning. There
is still a substantial accuracy gap.**

The same limitation shows up in the
[earlier imbalanced-task results](../issue367/tabicl/context-replay.md#what-does-the-average-hide).
The larger r0 model recalled 15.2% of minority cases and the released
predictor recalled 27.8%. Even the latter missed most minority cases.
Those scores come from different training histories and learning rate
schedules. The released predictor also used its own preprocessing and
temperature. None enters the four-arm comparison.
