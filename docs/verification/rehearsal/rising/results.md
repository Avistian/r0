# One million tables with increasing size

**Both runs finished. Hold the 50M launch.** The rising curriculum
improved peak memory use and covered far more long inputs. Stage A
still missed the 5% input-wait target. None of the three stages came
close to 30% active A100 MFU. An expensive curriculum needs evidence
that the extra practice improves the capabilities we care about.

[Control results](../control.md) · [Control curve](../control.csv) ·
[Rising curve](curve.csv) · [Training decisions](protocol.md) ·
[Separate CPU review](offline.md) · [Slower schedules](pace.md)

## Read the two tests separately

| Test | Labeled context | Questions | Main score |
| --- | --- | --- | --- |
| Original #367 development comparison | Up to 3,072 | 40,837 across 48 datasets, one split each | Skill, higher is better |
| Rehearsal monitor | Up to 4,096, 10,000 or 60,000 | The same 128 questions per split, two splits per dataset | Relative loss, lower is better |

Both use the same local development datasets. Average datasets within
each task and give the three tasks equal weight. On the monitor, first
average the two splits of each dataset. A per-dataset win gives a single
vote regardless of the number of examples or the size of the gain.

### Original TabArena Skill

| Predictor | Skill | Binary | Multiclass | Regression | First of four | Beat constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released TabICLv2 | 0.43225 | 0.24284 | 0.61500 | 0.43892 | 41 | 48 |
| Boosted trees | 0.37913 | 0.19078 | 0.55698 | 0.38964 | 2 | 44 |
| Control | 0.36766 | 0.18320 | 0.55793 | 0.36186 | 1 | 48 |
| Rising | 0.36199 | 0.18969 | 0.55003 | 0.34626 | 4 | 48 |

The 29 binary datasets supplied 26,080 queries, the seven multiclass
datasets 5,060 and the 12 regression datasets 9,697. There were no
ties for first place. All four of Rising's first places were binary.

The [evaluation](released_eval.py) restored both final pairs from
their 1M checkpoints. It matched every source, split, class ordering and
query identity against the [released single-view reference](../../issue367/tabicl/released.md).
It also checked the exact frozen tree reference. We used the original
Brier score for classification and RMSE for regression. Subtract the
predictor's error from the context constant's error, then divide by the
sum of those two errors. The context constant uses the training labels'
class frequencies or mean. Skill of zero matches it.

| First minus second | Skill difference | Paired 95% interval | Win / tie / loss |
| --- | ---: | ---: | ---: |
| Rising − Control | −0.00567 | [−0.02020, +0.00490] | 26 / 0 / 22 |
| Control − trees | −0.01147 | [−0.02539, +0.00100] | 25 / 0 / 23 |
| Rising − trees | −0.01714 | [−0.03319, −0.00307] | 23 / 0 / 25 |
| TabICLv2 − Control | +0.06459 | [+0.04732, +0.08406] | 46 / 0 / 2 |
| TabICLv2 − Rising | +0.07026 | [+0.04744, +0.09765] | 43 / 0 / 5 |
| TabICLv2 − trees | +0.05312 | [+0.03858, +0.06975] | 46 / 0 / 2 |

Rising beat Control on 21 of 29 binary, four of seven multiclass and one
of 12 regression datasets. It gained
0.00649 in binary Skill and lost 0.00791 on multiclass and 0.01561 on
regression. Those three changes each contribute one third of the
overall change. The interval for the overall gap crosses zero. The
clearest weakness relative to trees was regression, where Rising won
only one of 12 datasets.

To check sensitivity, omit one dataset at a time and recompute all
three task means. Rising minus Control ranges from −0.00837 to
+0.00072 overall. Removing a single multiclass dataset can reverse
the ranking. In contrast, the regression gap stays negative under
every such omission within regression, ranging from −0.01740 to
−0.01170. An independent calculation reproduced all six paired
intervals and all 18 task intervals.

The uncertainty intervals use 10,000 paired dataset resamples within
task. They omit pretraining-seed uncertainty. The released classifier
used temperature 0.9 and r0 used 1.0. The boosted tree grouped rare
categories on six datasets. Training histories and preprocessing differ.
The 71-dataset D16 panel and issue #25 remained sealed.

### The same questions with more context

| Label limit | Datasets at limit | Control | Rising | Rising − Control | Paired 95% interval | Lower loss on Rising |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 29 | 0.51386 | 0.51969 | +0.00583 | [−0.00027, +0.01229] | 21 / 48 |
| 10,000 | 21 | 0.50791 | 0.51429 | +0.00637 | [−0.00034, +0.01351] | 19 / 48 |
| 60,000 | 5 | 0.50583 | 0.50750 | +0.00167 | [−0.00667, +0.00982] | 22 / 48 |

**Keep Control as the starting baseline.** It costs less and has
slightly lower average loss at every limit. The uncertainty intervals
for the three gaps include zero. Going from 4k to 60k closes 0.00416
of the gap in favor of Rising. The paired change spans −0.01179 to
+0.00144 at 95%. It is too early to claim a reliable advantage in the
response to added labels.

The [comparison](context_change.py) kept each dataset's questions
fixed. Adding labels beyond 4k changed 20 binary, two multiclass and
seven regression datasets. The gap moved in favor of Rising on 18
and Control on 11. The other 19 had identical inputs at all three
limits. In total the three limits required 196 distinct episodes per
model. We checked both models against all 288 combinations of dataset,
split and limit, including the repeated inputs.

At the 60k limit, Rising had lower relative loss on average for
binary (−0.00663) and multiclass (−0.00591) problems. Its regression
penalty (+0.01755) outweighed both gains. Mean regression R² was
0.74852 for Control and 0.72936 for Rising. The largest regression
context held 53,812 labels.

For classification, the monitoring loss divides log loss by the log loss
of the context class frequencies. For regression it divides RMSE by the
context mean predictor's RMSE. The 4k check used 36 control and 81
rising checkpoints, counting initialization in each. The two curves
start at the same weights and relative loss of 1.518737.

| 4k monitor at one million | Control | Rising |
| --- | ---: | ---: |
| Binary log loss | 0.31600 | 0.31695 |
| Binary ROC AUC | 0.81141 | 0.80703 |
| Multiclass log loss | 0.30413 | 0.29869 |
| Multiclass ROC AUC | 0.95134 | 0.95105 |
| Regression R² | 0.73046 | 0.71529 |

A binary Skill gain on the original queries can coexist with worse
hard decisions on the 4k monitor. Both classes occur on each of its 58
binary splits. A minority represents less than 20% of the context on
31 splits. For the recall figures, average eligible splits within a
dataset before averaging datasets.

| Binary 4k monitor | Control | Rising |
| --- | ---: | ---: |
| Minority recall | 0.39823 | 0.37124 |
| Minority recall on imbalanced splits | 0.20878 | 0.16002 |
| Majority recall | 0.92923 | 0.92833 |
| Splits with zero minority recall | 16 | 17 |
| Splits predicting the majority for every query | 10 | 15 |
| Of those, splits with AUC above 0.5 | 9 | 14 |
| Of those majority-only splits, lower log loss than constant | 9 | 13 |

In all 25 majority-only observations the minority represented less
than 20% of the labeled context. The scores distinguished classes
on most of these splits, but the winning class never switched.
Keep the decision rule fixed for comparison. Monitor minority recall
alongside probability quality.

Rising's gap at 4k was already +0.00587 after A, with 900,000 versus
981,200 applied tables. Looking only at the rising checkpoints, the
4k change from the end of B to the end of C was +0.00061, paired
95% interval [+0.00002, +0.00122]. The corresponding C check at up
to 60k labels improved by 0.00023. A stage can preserve its intended
capability and still lose ground on a different context. This additional
comparison was exploratory.

### The five datasets that actually had 60,000 labels

Use the [nested comparison](nested_contexts.py) to compare the
identical five datasets at every length. The 4k and 10k labels were
prefixes of the 60k context. Average the two results for each dataset,
then give each of the five datasets one vote. Lower relative loss is
better. The last column subtracts Control from Rising.

| OpenML ID | Classes | Predictors | Control 4k | Rising 4k | Control 60k | Rising 60k | 60k gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46922 | 2 | 47 | 0.97487 | 0.99872 | 0.99257 | 0.99338 | +0.00081 |
| 46908 | 2 | 170 | 0.57275 | 0.64852 | 0.65657 | 0.46601 | −0.19056 |
| 46955 | 3 | 11 | 0.08140 | 0.07904 | 0.08014 | 0.07420 | −0.00594 |
| 46920 | 2 | 21 | 0.34718 | 0.34354 | 0.26984 | 0.31911 | +0.04927 |
| 46929 | 2 | 10 | 0.84391 | 0.82437 | 0.81666 | 0.80563 | −0.01103 |
| Mean | | | **0.56402** | **0.57884** | **0.56316** | **0.53167** | **−0.03149** |

At 10k the same five averaged 0.55809 for Control and 0.56812 for
Rising. At 60k, Rising led on three of five. Its average advantage
disappears if we omit 46908. The mean gap on the remaining four was
+0.00828. Omitting each dataset in turn gave gaps from −0.05168 to
+0.00828. There are no regression tasks here. All five have at most
170 predictors. This evidence cannot qualify a 60,000 × 512 model.

### Why can raw and relative loss disagree?

At 60k, 46908's two context constants had log losses of 0.04996
and 0.04941. Rising reduced raw log loss by 0.00948 on average on
that dataset. Dividing each split by its unusually small denominator
magnified the improvement. On 46920, raw loss rose 0.03390. Its
denominators were around 0.69, so the penalty on the relative scale
was much smaller.

Across those same five, Control's mean raw log loss fell from 0.18000
to 0.16923 as the label limit rose from 4k to 60k. Rising went from
0.18018 to 0.17237. Control led on this mean at both endpoints. The
example illustrates why a long-context claim should show both metrics
and the individual datasets.

## Count the inputs before judging efficiency

The two runs started with identical parameters and shared a recipe
for assigning generators within each stage. The [rising schedule](protocol.md)
changed the height and width distribution, A/B/C counts, capacity
limits, accumulation, rate clock, early regression damping and
regression target limits. These are measurements of two complete recipes.
A comparison of two such runs cannot isolate the effect of the ramp.

| Stage | Tables | Rows on average | Predictors on average | Classifier updates | Regressor updates | Refused proposals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 900,000 | 901.4 | 29.88 | 3,569 | 1,787 | 1,759,365 |
| B | 70,000 | 5,913.0 | 36.03 | 458 | 230 | 186,634 |
| C | 30,000 | 12,134.7 | 40.10 | 232 | 122 | 79,014 |

An independent recount linked every accepted proposal to its learner
event, address, feature digest and optimizer step. For each of the
**1,000,000 distinct prepared inputs** in Rising there is exactly one
applied update containing it. We counted 780,252 accepted graph fits,
161,248 additional disjoint draws and 58,500 Equal-weight tables.
We never used more than four draws per fit. Different fits may still
learn similar functions. The 2,025,013 refusals consumed CPU time and
contributed zero training tables.

The two rehearsals shared 505,783 accepted addresses in the rehearsal
range. Only eight of them gave identical prepared feature matrices.
The remaining 505,775 shared addresses had different features. No matrix
appeared at a different address across the two runs. Keep the two
trajectories separate.

| Coverage | Control | Rising |
| --- | ---: | ---: |
| Tables with categorical predictors | 663,219 | 665,525 |
| Categorical predictors as a share of all predictors | 36.89% | 37.27% |
| Feature cells | 19,765,346,393 | 54,711,379,786 |
| More than 4,096 rows | 8,262 | 46,249 |
| More than 25,000 rows | 428 | 5,320 |
| More than 50,000 rows | 84 | 1,184 |
| At least 25,000 rows and 256 predictors | 10 | 188 |
| Exactly 512 predictors | 34 | 19 |
| Exactly 60,000 × 512 in training | 0 | 0 |

Rising's 188 long and wide tables supplied 5.50% of all feature
cells. They included 55 binary, 69 multiclass and 64 regression
problems. The separate tests at exactly 512 columns at all three upper
row limits computed gradients for each specialist and discarded them.
No qualification table entered the counts above.

## Find the bottleneck by stage

| Rising stage | Tables/s | Input wait | Longest queue wait | Active MFU | Whole worker MFU | Median / peak allocated GiB | Batches in 65–72 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 115.27 | 7.713% | 54.142 s | 4.21% | 3.64% | 66.60 / 70.35 | 4,133 / 7,191 |
| B | 12.92 | 0.026% | 0.020 s | 9.36% | 7.38% | 65.47 / 69.73 | 1,629 / 2,956 |
| C | 4.32 | 0.027% | 0.015 s | 13.63% | 8.05% | 63.39 / 69.64 | 931 / 2,498 |

Active time includes transfers and exposed input wait. Whole worker
time includes setup, checkpoint writes, reviews and other overhead.
Divide estimated training FLOPs per second by 312 TFLOP/s for A100
BF16 MFU. Across the trajectory, active MFU went from 4.34% to 8.84% and
whole worker MFU from 2.48% to 6.45%. Worker throughput fell from
67.56 to 36.15 tables/s because the tables themselves grew. Peak
reservation reached 77.46 GiB for Rising. Peak allocation inside
the target band did not imply that most C batches filled that band.

Wait as a fraction of all active time fell from 21.11% to 3.00%.
The latter masks a problem. In A the learner lost 589.58 seconds
waiting for the queue and another 12.63 to exposed transfer. It waited
longer than a second for inputs 162 times. B and C recorded short
queue waits too. Neither run achieved zero stalls.

A slower learner can reduce exposed wait even if production throughput
falls. For example, the idealized supply measured from all Stage A
proposal CPU times fell from 137.19 tables/s to 123.97. The learner
itself went from 191.85 to 124.90 tables/s. The latter figure excludes
input waits. A mean almost matching demand leaves little margin for
variation across producers, spillover at checkpoint boundaries and
large individual proposals.

The [54-second stall](stall.md) motivated an exact phase calculation
for Gaussian process kernels. A CPU replay reduced the cost of one
outlying proposal by about 23%. Another replay showed that merging
[short final updates](updates.md) would remove 113 undersized steps
without dropping a table. Neither change entered either trajectory.
We still need to measure the combined improvement.

## What changed in training stability

Control triggered 112 loss spikes, all on regression. Rising recorded
none. Its training objective bounded 2,461 of 129,456,874 regression
query targets across 2,125 tables. The largest raw absolute standardized
target still exceeded 40 million. Validation retained every original
value. A direct comparison of peak scalar losses would confound this
objective change with model quality.

Rising damped 356 of 1,787 A regression updates. It still recorded
15 gradient spikes across all stages, compared with 11 for Control.
The alarm checks ran before damping. All three of the earlier stopped
attempts remain separate. See the [ordered intervention history](protocol.md)
before attributing any improvement to a single change.

## What was paid and what remains uncertain

| Posted USD | Control | Rising |
| --- | ---: | ---: |
| Successful A calls | 13.96199212 | 15.32849556 |
| Successful B calls | 3.15230197 | 11.66164242 |
| Successful C calls | 7.99626230 | 19.97871733 |
| Complete training trajectory | **25.11055639** | **46.96885531** |
| Failed start and short checks, or three stops | 1.07566304 | 4.65631122 |
| All attributable charges | **26.18621943** | **51.62516653** |
| Reserved against approved cap | 67.68893956 / 75 | 133.14575688 / 150 |

The combined **$77.81138596** is the sum posted for the two
experiments. Both billing windows include the last training hour,
through 23:00 UTC on 21 December and 10:00 UTC on 22 December 2026
respectively. Provider adjustments remain possible. Reservations
track the maximum allowed charge on submission. They stay on the
ledger after early termination. Local verification and replay incurred
no additional provider charges.

Rising used 2.77 times as many feature values for 1.87 times the
successful training cost. That is $0.86 per billion feature values
versus $1.27 for Control. Cell count measures input volume. Computation
also depends on the individual table dimensions.

The successful workers ran for 14,802.29 and 27,666.32 seconds. Of
that time, 4,868.01 and 4,552.78 seconds went to waiting on development
reviews. The last Rising review alone held the GPU for 65.36 minutes.
At $0.00169196 per second and the respective ratios of posted to
modeled worker cost, removing the measured waits would save roughly
$8.26 and $7.73. That would leave about $16.85 and $39.24 for
these trajectories. The estimates assume local CPU scoring and retain
other measured overhead. The [separate review path](offline.md) still
requires a live recovery test.

### Would the previous gate fit a larger pair?

The [local timing check](review_capacity.py) ran both untrained
profiles on matched synthetic tensors with four CPU threads. The
[18 measurements](review-time.jsonl) cover 128 queries, two binary
shapes with 10 and 170 predictors and one regression shape with nine.
At the highest limit the regression example used 53,812 labels.
Times sum the three forwards per profile. RSS is peak process memory.

| Label limit | 15.31M seconds | 56.10M seconds | Ratio | Larger peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 4,096 | 12.19 | 38.14 | 3.13× | 2.26 GiB |
| 10,000 | 36.69 | 104.36 | 2.84× | 2.83 GiB |
| 60,000 | 591.98 | 1,453.64 | 2.46× | 11.36 GiB |

To stress the synchronous design, multiply just the final C review
wait by the unrounded C ratio. Keep all other seconds unchanged.
Reserve the original 90 seconds of shutdown margin. Control would need
10,671 seconds with 7,710 available. Rising would need 10,512 with
8,860 available. Both would fit under the launcher's 12,000-second
maximum in this scenario, but would keep paying for idle accelerator
time. A full panel includes other shapes and local data preparation.
These are sensitivity estimates. No large trained pair ran the panel.

Save a recoverable checkpoint, release the accelerator, run the long
reviews one at a time on this 16 GiB host and require a passing receipt
before advancing. Retain the numerical checks and fixed synthetic
monitor on the learner.

Read [the schedule study](pace.md) for a 50M plan with local reviews,
a larger model, a slower ramp and an explicit allowance for the exact
60,000 × 512 training shape. Price feasibility alone cannot qualify
the job. Recheck input delivery, sustained MFU, the actual paired
optimizer and checkpoint recovery at the intended shapes before scaling.
