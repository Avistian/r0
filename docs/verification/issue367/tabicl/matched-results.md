# Which mixture should we use for the next transformer experiment?

**Carry forward `g35-native-b1-h0-m6`.** The searched recipe came
first on the development panel with each training seed. Its mean skill
of **.34954** beat Native-heavy by **.00394**. The wider paired
interval against Native-heavy includes zero. We have a practical
choice for comparing architectures and a close second choice.

Use the actual table assignments below. The 35% is a fraction of
physical tables. It varies sharply by task and produces different loss
weights in the two predictors. In the first draw, 2,168 of the 3,500
graph tables came from the initial graph bank, 265 from the additional
mixed draw, 683 from the rare binary draw and 384 from the wide draw.
Use the broad setting, moderate difficulty and 6% mask setting from
the search. Existing missingness and the selection rules leave 1,098
tables with missing values, including 381 with an additional mask.

**Important qualification.** In this comparison we used synthetic
table digests to seed some random choices. Those digests included
reserved query rows. The probes only scored labeled context rows,
but a different synthetic query label could have changed the draw.
The initial comparison remains exploratory. The follow-up audits this policy
with context-only randomization from the same parent bank. Keep that
repeat separate from the six-way ranking.

## What we measured

1. Train a TabICLv2-style transformer from scratch on synthetic data.
   Each run trains one predictor for classification and one for regression,
   56,097,233 parameters together. Each query gets one prediction.
   The reported means combine scores over training seeds. There is no
   averaging of probabilities or predictions across models.
2. Check 72 candidate policies on synthetic tables before allocating
   a training pair to the top synthetic score. Include three fixed
   mixtures, a graph-only draw and the original control. This yields
   six recipes, each trained twice. Only those six have measured transfer
   in this comparison.
3. At 5,000 and 10,000 updates verify each prediction against the local
   targets on the same 48 development datasets. The decision uses the
   10,000-update checkpoint. The two seeds are 36701 and 36702.
   A separate panel of 192 synthetic functions checks whether shuffling
   labeled outcomes hurts. All six pass that check and the comparisons
   against a linear model and five nearest neighbors.
4. For each dataset use the sum over classes of squared probability
   error, averaged over queries, or regression RMSE. Let C be the same
   loss for a constant trained on the labeled rows and L the model loss.
   The score is `(C − L) / (C + L)`, with zero for a zero denominator.
   Higher is better. Zero matches the constant. A score of one means zero loss against a nonzero constant loss.
5. Average over seeds within a dataset and over datasets within each task.
   Give binary classification, multiclass classification and regression
   equal weight. Drop any recipe losing more than .02 on a task compared
   with the original control. All six met this guard. The original issue
   has separate release criteria. The held-back reporting panel played
   no part in selection.

## What to generate

Counts below are distinct physical tables in one run. Each row totals 10,000. The column named Equal-weight is one older source. The original control combines all four older sources equally.

| Recipe | New graphs | Native | History | Nine-wide | Equal-weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original equal | 0 | 2,500 | 2,500 | 2,500 | 2,500 |
| All graphs | 10,000 | 0 | 0 | 0 | 0 |
| Matched equal | 5,000 | 1,250 | 1,250 | 1,250 | 1,250 |
| Native-heavy | 5,000 | 2,250 | 1,250 | 1,250 | 250 |
| History + Nine-wide | 5,000 | 0 | 2,500 | 2,500 | 0 |
| Search challenger | 3,500 | 1,946 | 1,953 | 1,952 | 649 |

The 35% challenger uses **2,950 binary, 275 multiclass and 275 regression graphs**. New graphs thus account for 88.48% of binary tasks and 8.25% of regression tasks. Drawing 35% graphs within each task would create a different experiment. Use the actual schedules when comparing architectures.

## What reached the model

Each physical table gives four disjoint views of 768 labeled rows and 256 query rows. These counts describe the 40,000 views per run. Categories means at least one explicitly categorical column. The last column counts views with a query category absent from its labeled rows. Some original numeric columns also carried categorical information.

| Recipe | Binary | Multiclass | Regression | Categories | Missing | Over 64 columns | Unseen level |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original equal A | 3,612 | 21,668 | 14,720 | 1,476 | 200 | 564 | 0 |
| Original equal B | 3,480 | 21,940 | 14,580 | 1,440 | 176 | 572 | 0 |
| All graphs | 13,336 | 13,332 | 13,332 | 30,000 | 0 | 0 | 12,463 |
| Matched equal | 13,336 | 13,332 | 13,332 | 28,888 | 7,488 | 3,576 | 7,951 |
| Native-heavy | 13,336 | 13,332 | 13,332 | 28,888 | 7,488 | 3,576 | 7,982 |
| History + Nine-wide | 13,336 | 13,332 | 13,332 | 28,888 | 7,516 | 3,656 | 8,065 |
| Search challenger | 13,336 | 13,332 | 13,332 | 28,652 | 4,392 | 3,416 | 6,133 |

The original control uses two different draws. Every corrected recipe keeps its 10,000 physical tables fixed between seeds. The five corrected recipes share task positions, class counts, output permutations and update counts for each predictor within each seed. The original control does not share these constraints. Its comparison with a corrected recipe measures the whole set of changes.

## Which recipe scored highest?

| Training population | 5,000 | 10,000 | Seed A | Seed B | Binary | Multiclass | Regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Search challenger | 0.32595 | **0.34954** | 0.35049 | 0.34859 | 0.16997 | 0.53488 | 0.34377 |
| Native-heavy | 0.31707 | **0.34560** | 0.35010 | 0.34110 | 0.16889 | 0.52428 | 0.34362 |
| Original equal | 0.31102 | **0.34301** | 0.34280 | 0.34322 | 0.16124 | 0.52109 | 0.34670 |
| Matched equal | 0.32112 | **0.34228** | 0.34268 | 0.34187 | 0.17095 | 0.51370 | 0.34218 |
| History + Nine-wide | 0.32430 | **0.34142** | 0.34607 | 0.33678 | 0.16808 | 0.51492 | 0.34127 |
| All graphs | 0.30166 | **0.33174** | 0.33766 | 0.32583 | 0.16354 | 0.50401 | 0.32769 |
| Tree reference | — | 0.37913 | — | — | 0.19078 | 0.55698 | 0.38964 |
| Released TabICLv2 | — | 0.43225 | — | — | 0.24284 | 0.61500 | 0.43892 |

The challenger gained .00873 on binary and .01379 on multiclass
relative to the original control. It lost .00293 on regression. The
matched equal recipe was marginally ahead on binary and the original
control was ahead on regression. No single recipe won every task.

The challenger also improved .02359 from 5,000 to 10,000 updates,
with a paired interval of [+.01619, +.03258]. Both training seeds
improved. Over this interval, extra training on the same recipe
mattered more than the final .00394 gap between the top two recipes.
The optimizer schedule was designed for 10,000 updates. These two
checkpoints cannot predict what doubling training again would do.

## How stable is the recommendation?

| Search challenger minus | Mean | Seed A | Seed B | Paired 95% | Simultaneous 99.667% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native-heavy | +0.00394 | +0.00039 | +0.00749 | [+0.00041, +0.00800] | [−0.00103, +0.01020] |
| Original equal | +0.00653 | +0.00769 | +0.00537 | [+0.00226, +0.01090] | [+0.00008, +0.01275] |
| Matched equal | +0.00726 | +0.00781 | +0.00671 | [+0.00225, +0.01269] | [+0.00043, +0.01539] |
| History + Nine-wide | +0.00811 | +0.00443 | +0.01180 | [+0.00378, +0.01306] | [+0.00233, +0.01538] |
| All graphs | +0.01779 | +0.01283 | +0.02276 | [+0.01055, +0.02596] | [+0.00779, +0.03011] |

The 10,000 resamples keep the whole dataset and both seeds together.
Each replicate draws 29 binary, 7 multiclass and 12 regression datasets
with replacement inside their own tasks. We planned the 15 contrasts
together, so the wider intervals use 0.05/15 as their two-sided error
rate. A clear winner must beat every alternative on each seed and
have a positive lower bound in every wider comparison. Native-heavy
prevents that conclusion. With only two seeds these intervals measure
sensitivity to datasets and cannot cover training randomness generally.

To check numerical precision, we computed a million more resamples
and approximated the discrete bootstrap distribution directly. Both
checks leave the adjusted lower bound negative against Native-heavy
and slightly positive against the original control and matched equal.
The original decision is unchanged.

## What changes under different dataset weights?

| Training population | Equal per dataset | Leads after one omission | Leads after resampling | Chosen after task guard |
| --- | ---: | ---: | ---: | ---: |
| Search challenger | 0.26663 | 48 / 48 | 9845 / 10,000 | 9845 / 10,000 |
| Native-heavy | 0.26440 | 0 / 48 | 127 / 10,000 | 127 / 10,000 |
| Original equal | 0.26009 | 0 / 48 | 16 / 10,000 | 16 / 10,000 |
| Matched equal | 0.26374 | 0 / 48 | 12 / 10,000 | 12 / 10,000 |
| History + Nine-wide | 0.26196 | 0 / 48 | 0 / 10,000 | 0 / 10,000 |
| All graphs | 0.25423 | 0 / 48 | 0 / 10,000 | 0 / 10,000 |

Giving each individual dataset the same vote gives 29 of 48 votes
to binary problems. The challenger still comes first. The omission and
resampling columns retain the original one-third task weights. Removing
each dataset once leaves the choice unchanged. The resampling counts
describe this development panel. They cannot establish the probability
of winning on fresh data.

## Where did performance change?

| Training population | Categorical | Missing | Wide | Imbalanced | Other binary | Minority recall | Binary AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Search challenger | +0.00602 | +0.01089 | +0.00659 | +0.00723 | +0.01057 | 15.83% | 0.80704 |
| Native-heavy | +0.00468 | +0.00976 | +0.00277 | +0.00417 | +0.01193 | 14.44% | 0.80611 |
| Original equal | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | 15.98% | 0.80113 |
| Matched equal | +0.00158 | +0.00653 | −0.00001 | +0.00690 | +0.01316 | 14.83% | 0.80873 |
| History + Nine-wide | +0.00121 | +0.00855 | +0.00446 | +0.00519 | +0.00888 | 15.16% | 0.80609 |
| All graphs | −0.00550 | +0.00581 | −0.00146 | −0.00238 | +0.00804 | 13.07% | 0.80474 |

The first five columns are changes against the original control,
averaging datasets equally within each subset. There are 33 categorical,
11 missing-value, 7 wide, 16 imbalanced and 13 other binary datasets.
The subsets overlap. The last two columns give absolute recall for
the less common class on the 16 imbalanced datasets and ROC AUC on
all 29 binary datasets.

On the imbalanced group the challenger achieves 91.65% accuracy
but finds only 15.83% of the minority cases. Released TabICLv2
achieves 92.44% accuracy and finds 27.81%. Across all 29 binary
datasets the change in skill attributable to the more common class
was +.00906 and the contribution from the minority was −.00033.
Better ordering and better probabilities for the majority can raise
average skill while recall remains low.

Excluding all 1,726 query vectors with an exact match to a labeled
row leaves 39,111. The challenger stays first at .33977 versus .33511
for the original control, but the paired 95% interval on the difference
is [−.00019, +.00965].

## Can selection alone reach the reference?

| What we let ourselves select after seeing the answers | Mean skill |
|---|---:|
| One recipe across all datasets | .34954 |
| A recipe per task, trying all 216 possible assignments | .35084 |
| A recipe per dataset, averaging seed scores | .35444 |
| A recipe and a seed per dataset | .36462 |
| Diagnostic boosted tree | .37913 |
| Released TabICLv2, single view | .43225 |

The last three selection exercises use the correct answers. Even
the best such choice among these twelve runs trails the diagnostic
tree. This bounds what selecting from these particular runs could
do on these examples. It imposes no ceiling on future training.

The actual challenger trails the tree by .02959 [−.04682, −.01420]
and the released model by .08272 [−.10831, −.05953], using challenger
minus reference. The biggest task gap to the release is regression
at .09515. The challenger's normalized RMSE is .51344 versus .42106.
Its central 90% intervals cover 92.31% of targets with mean normalized
width 1.6352, versus 90.33% at width 1.1614. The tree diagnostic groups
rare levels for six datasets. Released TabICLv2 is the only measured
pretrained reference. Mitra was not evaluated.

Aggregate result SHA-256 `202cf6d946a36d8e61209859a731640c0a1221ffad03d9ca293b70eeb6f53dca`

## Reproduce the decision

Start with the [fixed comparison rule](matched-plan.md), [training
population](matched-selection.md) and [input audit](matched-publication.md).
The [complete outcomes](outcomes), [evidence recipes](reproduce-outcome.md)
and [archive revisions](archive-pins.md) separate local checks that
need the original files from the anonymous teaching examples.

```sh
doc=docs/verification/issue367/tabicl
python -I "$doc/course_replay.py" "$doc/outcomes/errors.csv" \
  --sha256 365e7e6b586561622ab809a1c82cf9503c5a553a8592217fc77621563569c759
```

Read the [bootstrap audit](precision.md), [class breakdown and exact
input matches](binary-transfer.md), [predictor replay](predictor-replay.md)
and [training history](training-trace.md). The [gap exercise](reference-gap.md)
and [answers](reference-gap.json) reproduce the four levels of selection.
The
[context-only repeat](context-replay.md#did-the-selected-recipe-survive-the-corrected-draw)
uses the same 48 datasets with a second draw of training examples.
In that check, the corrected draw also beat the control on both seeds.
The original selection stays fixed.

For the next architectural comparison keep [the two ordered schedules](paired-stream.md)
fixed. The two predictors see [different loss weights](training-weights.md).
A new source draw, row permutation or altered optimizer exposure would
make a difference harder to attribute to the architecture.
The [original operator gate](../decision.md) stays separate.
