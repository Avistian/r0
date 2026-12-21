# Longer training helped all three layouts

**Keep the TabICL-like control as the reference.** Latent rows (C1)
scored highest, and the difference from the control was only +0.00233
Skill. The [predeclared promotion rule](../long-plan.md) requires +0.01.
Interleaving (B) led at halfway. Both challengers cleared the task and
memory checks. All three are within 0.01 of the best. This experiment
supports spending more updates on the frozen mixture. It gives little
reason to change the reference architecture.

| Layout | Start | 5,000 updates | 10,000 updates | Second-half gain | Paired 95% interval for gain |
|---|---:|---:|---:|---:|---:|
| A · TabICL-like control | −0.15551 | 0.31768 | 0.33874 | +0.02106 | [+0.01516, +0.02761] |
| B · Interleaved attention | −0.16531 | 0.32059 | 0.33983 | +0.01924 | [+0.01416, +0.02503] |
| C1 · Latent rows | −0.15840 | 0.32002 | **0.34107** | +0.02105 | [+0.01379, +0.02923] |

These [scores](progress.json) and [paired changes](duration.json)
come from 48 local development datasets. Skill is the reduction in
error relative to a context-only constant, divided by the sum of those
two errors. A positive value beats the constant. Classification uses
Brier score and regression uses RMSE. The two seeds are paired within
each dataset. Binary, multiclass and regression each have one third of
the weight. Every interval uses 10,000 paired dataset resamples within
task. Two training seeds leave considerable uncertainty about future runs.

## Explore the results offline

Run this from the checkout root with a fresh output filename.

```bash
mkdir -p outputs
python -I -S docs/verification/issue35/longer.py outputs/architecture35-longer.html
```

Open the file locally. Choose **Multiclass** and **C1**. Click
**Highest Δ Skill** to inspect dataset 46. Then switch to regression,
select A and inspect dataset 7. The two seeds show how much progress
depends on the task. The training loss slider compares the same
500-update interval in each layout. The [generator](../longer.py)
uses only the anonymous tables. The [replay guide](../longer-replay.md)
includes the commands to verify them.

## Is the leader reliable?

| Final comparison | Mean | Seed 36701 | Seed 36702 | Paired 95% interval | Adjusted 97.5% interval |
|---|---:|---:|---:|---:|---:|
| B minus A | +0.00109 | +0.00164 | +0.00054 | [−0.00385, +0.00632] | [−0.00454, +0.00710] |
| C1 minus A | +0.00233 | +0.00271 | +0.00195 | [−0.00468, +0.01295] | [−0.00520, +0.01448] |

The two challengers finished ahead of A on both seeds in aggregate.
B beat A on both seeds on 14 datasets. C1 did so on 11. The
[decision](decision.json) uses the final weights and adjusts interval
coverage for the two comparisons. Neither interval excludes zero.
The upper bound for C1 still permits a useful gain, so the results
also leave room for a stronger C1 at another scale.

![Paired differences from A at 10,000 updates](effects.svg)

**One dataset can reverse the lead.** On multiclass dataset 3, C1
reduced Brier from 0.04347 to 0.02381 under seed 36701 and from 0.06480
to 0.03969 under seed 36702. That gives +0.09430 Skill on one of only
seven multiclass datasets. Each gets 1/21 of the task-balanced score.
Omit dataset 3 and recompute the multiclass average, and C1 falls
0.00253 behind A. On regression dataset 7, A won on both seeds. The
[query counts and squared sums](traces.json) reconstruct these two
effects directly from the [final errors](errors-10000.csv).

When we remove one dataset at a time and keep task weights fixed, the
B lead ranges from −0.00072 to +0.00279 and the C1 lead ranges from
−0.00253 to +0.00380. The second-half improvement behaves differently.
It stays positive for every omission. Its smallest value is +0.01930
for A, +0.01729 for B and +0.01869 for C1. The [midpoint errors](errors-5000.csv)
and final errors use the same episode for every comparison.

## Where did the extra updates help?

| Layout | Binary gain | Multiclass gain | Regression gain | Datasets gaining on both seeds | Datasets losing on both |
|---|---:|---:|---:|---:|---:|
| A | +0.00655 | +0.04050 | +0.01613 | 27 | 5 |
| B | +0.00954 | +0.03142 | +0.01676 | 36 | 3 |
| C1 | +0.00673 | +0.03437 | +0.02204 | 29 | 6 |

The mean across seeds improved on all seven multiclass datasets for
every layout. Each final model beat the constant on the same 47 of 48
datasets. Dataset 44, an imbalanced binary task with missing values and
categorical predictors, remained below the constant on both seeds.

The gain is measured within a run. At the midpoint the learning rate
was still decaying. We did not compare an independently optimized
5,000-step training schedule at medium width. The [earlier small
screen](../analysis.md) used different dimensions and a shorter cosine
schedule. The total gains over those smaller models were +0.03416,
+0.03449 and +0.03921 for A, B and C1. That difference combines scale
and duration.

## Check for collapse and missed rare classes

Every final model passed both the [GPU BF16](confirmation.json) and
[CPU FP32](cpu-confirmation.json) tests of context-label use. The
96 monitoring tables were disjoint from training. Each layout showed
progress at [the two earlier checks](interim.json). For regression the
final GPU RMSE was 0.384–0.401 with correct labels and 1.003–1.017
after shuffling. The constant scored 1.008. The largest absolute
CPU–GPU difference in mean error across all three tasks was 0.000139.

On the 12 real regression datasets, prediction spread was below 0.001
of target spread in 62 of 72 model–dataset pairs at initialization.
[No pair](spread.csv) was below the threshold at step 5,000 or 10,000.
The lowest final spread ratio was 0.420. The [prediction intervals](metrics.json)
covered 92.2–92.4% of regression targets on average for nominal 90% coverage.

**Could the models just match rows?** On the 48 development datasets,
2,390 of 40,837 queries had an exact match for all encoded features in
the same context. I [excluded those queries](../overlap.md) and rescored
the other 38,447. All three models still improved with more training.
Final Skill on this subset was 0.32987 for A, 0.33238 for B and 0.33246
for C1. The original decision uses all queries.

**Rare-class decisions still need work.** These figures average over the
16 imbalanced binary datasets and both seeds. The final column counts
dataset–seed pairs with no correctly identified minority example.

| Layout | Minority recall at 5k | Recall at 10k | Final majority recall | Final ROC AUC | No hits out of 32 |
|---|---:|---:|---:|---:|---:|
| A | 17.32% | 14.75% | 99.12% | 0.791 | 12 |
| B | 19.52% | 16.30% | 99.04% | 0.787 | 11 |
| C1 | 17.00% | 14.80% | 99.06% | 0.790 | 10 |

The [threshold diagnostics](minority.csv) show that minority recall fell
in all three layouts while ranking performance held steady or improved.
The models can assign a higher risk to a positive case without making
that class the most likely one. A useful next test would set a decision
threshold on separate validation data and measure the recall and
false-positive tradeoff on new tasks. No development threshold tuning
or prediction ensemble entered these scores.

**Could the models identify more positives?** After the comparison,
I kept the same probabilities and called a case positive when its
minority probability exceeded the minority fraction in the labeled
rows. This [diagnostic](thresholds.csv) uses the final weights. The
false-positive rate is the fraction of majority cases called positive.

| Layout | Default recall | Default false-positive rate | Context rule recall | Context rule false-positive rate |
|---|---:|---:|---:|---:|
| A | 14.75% | 0.88% | 84.32% | 42.46% |
| B | 16.30% | 0.96% | 84.25% | 42.59% |
| C1 | 14.80% | 0.94% | 85.57% | 44.67% |

This rule found at least one minority case on every dataset and seed.
It also misclassified more than two in five majority cases. The
models have a ranking signal, and the decision threshold matters.
This exercise supplies no defensible production threshold. The
[replay](../longer-replay.md#check-the-minority-decision-rule)
keeps it separate from selection.

![Calibration on binary and multiclass development tasks](calibration.svg)

![Regression residuals normalized by query target standard deviation](residuals.svg)

## How close are we to the references?

The historical [paper-width r0 control](../../issue367/tabicl/context-replay.md)
scored 0.32838 halfway and 0.34911 at 10,000 updates on this panel.
The [released TabICLv2 predictor](../../issue367/tabicl/released.md)
scored 0.43225. The best current model, C1, trails those references by
0.00804 and 0.09118 respectively. These are historical comparisons with
different training conditions. The released predictor also has its own
preprocessing. No new reference weights were used or trained here.

## What was held fixed?

- The [frozen #367 draw](../uniqueness.md) has 9,351 graph-based and
  649 Equal-weight tables. Each of four passes takes a disjoint window
  from each table, with 768 context and 256 query rows. Each layout
  trained from scratch with both seeds. The two specialists together
  saw 40,000 views per run. All six models used the same underlying
  views. The 48 real datasets remained local and separate from training.
- The [medium configuration](../../../../src/r0/modules/model/lib/tabicl_config.py)
  has width 80, eight heads, 64 column inducing points and 2, 2 and 8
  blocks for columns, rows and in-context learning. Classification and
  regression have separate weights. In total A and B have 15,313,369
  parameters, C1 has 15,315,289. The shared starting tensors match
  within each seed. All layouts used the same FP32 Muon optimizer,
  BF16 activations, clipping and learning-rate schedule.
- C2 was excluded after the [small decision](../small/decision.json).
  The task weighting, minimum +0.01 improvement, −0.02 per-task floor
  and 64 GiB limit at 10,240 × 512 were fixed before this follow-up.
  Only the development panel entered the analysis. It has informed
  previous decisions. The separate reporting panel stayed untouched.

## What should change next?

The [hardware survey](hardware.csv) makes C1 interesting for efficiency.
At 10,240 × 512 it took about 20% less update time than A on the same
A100, at the same 5.97 GiB peak. B used 9.95 GiB. Actual training
MFU was 0.60–0.80% on the narrower frozen views. Before large-scale
training, measure A and C1 with matched batching and GPU variants on
the intended distribution, and verify transfer on another independent
draw. Keep B in the retained set. The current evidence leaves both
production throughput and reference-level accuracy open.

See the [verification and cost record](../longer-verification.md) for
the $24.49 reservation, $10.89 worker estimate, $10.90 in posted usage,
[query isolation](isolation.csv) and [run identities](identities.csv).
