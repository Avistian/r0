# Most of the gain came from datasets with 3,072 labels

**Keep the 10,000-update model as the reference for the next experiment.**
The varied schedule scored .35374 on the 48 development datasets. It
gained .00400 over fixed and .00463 over its starting weights. Both
differences were positive on both seeds and both intervals excluded
zero. Both gains fell short of the .005 minimum in the
[plan](context-training-plan.md#decide-from-four-complete-runs).
The intervals still include gains of .005. This study leaves the size
of the benefit uncertain.

The [selected mixture](context-replay.md) remains
`g35-native-b1-h0-m6` on its corrected draw. The best mean in this
experiment still trails the official single-predictor TabICLv2 result
by .07851. About 94% of the starting gap remains. We did not measure
Mitra. The original [operator decision](../decision.md) stays separate.

## What the transformer actually saw

Each seed had already trained on four disjoint views of every one of
10,000 synthetic tables. Each view supplied 768 labeled rows and 256
queries. That makes 40,000 views of 10,000 distinct problems. Adding
another pass could help for at least two reasons. More updates might
help on their own, or more examples of the same problem might help
the model learn to use longer contexts.

Start both schedules for a seed from exactly the same classifier and
regressor. Use the same new optimizer, cosine learning rate schedule,
2,500 updates, batches of four, shuffled tables and 2,560,000 query
targets. Give Fixed 768 labels on every table. Give Varied 768 on
half, 1,536 on a quarter and 3,072 on a quarter. Both schedules repeat
previously supervised questions. Neither introduces a new table.
The [input audit](context_inputs.py) reproduced the row, target and
class assignments. The [training logs](context-history.md) confirm
the initial evaluation and all four terminal measurements.

Varied reads twice as many labeled rows in this pass. It took 23% more
time after staging on average and used 2.95 times the peak allocated
GPU memory. Its largest peak was 27.16 GiB. The experiment measures
the combined effect of the schedule and that additional exposure.
The two schedules have equal numbers of updates and targets but different
amounts of computation.

## Follow one score through the calculation

For classification use the mean sum of squared probability errors over
classes. For regression use root mean squared error. The constant predictor
uses the labeled class frequencies or target mean. If its error is C
and the transformer's error is E, the score is (C − E) / (C + E).
An error half as large as the constant's gives a score of one third.
Average the scores within each task, give each task a third of the
weight, then average the two seeds. Every question gets one prediction
per model. We never average probabilities across seeds.

| Model | Binary (29) | Multiclass (7) | Regression (12) | Seed 36701 | Seed 36702 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Start | .17003 | .53201 | .34529 | .35276 | .34546 | .34911 |
| Fixed | .16989 | .53001 | .34933 | .35401 | .34548 | .34974 |
| Varied | .17367 | .53320 | .35436 | .35909 | .34840 | .35374 |
| Released TabICLv2 | .24284 | .61500 | .43892 | — | — | .43225 |

The release uses its own weights. Each row for r0 comes from the same
two training seeds. Each seed has a classifier and a regressor trained
from scratch on synthetic tasks. Each development dataset supplies
context at prediction time. No real rows enter optimizer updates.

### Apply the rule before looking at subgroups

| Difference | Seed 36701 | Seed 36702 | Mean | Paired interval | Improved on both |
|---|---:|---:|---:|---:|---:|
| Varied − Fixed | +.00507 | +.00292 | +.00400 | +.00121 to +.00667 | 28 / 48 |
| Fixed − Start | +.00126 | +.00001 | +.00063 | −.00178 to +.00268 | 19 / 48 |
| Varied − Start | +.00633 | +.00294 | +.00463 | +.00195 to +.00736 | 31 / 48 |

For each difference take 10,000 bootstrap samples with seed 36709,
drawing datasets with replacement within each task. Keep the two
seeds for each dataset together. The main comparison uses a 95%
interval. Each of the two comparisons with Start uses 97.5% to allow
for testing both. Require a mean of at least .005, two positive seed
differences, no task loss greater than .02 and a positive lower endpoint.
These intervals describe dataset variation conditional on this bank
and these seeds. We have already used this development panel repeatedly.

The smallest Varied gain over Fixed was +.00319 on multiclass. The
other two were +.00378 on binary and +.00503 on regression. The
synthetic monitor alone would have given a different impression.
Its final balanced score averaged .44708 for Fixed and .44626 for
Varied. It used 768 labels throughout. The small synthetic advantage
for Fixed did not transfer to the mean development score.

### Where did the difference come from?

| Labeled context | B / M / R | Start | Fixed | Varied | Released | Varied − Fixed | Contribution to overall change |
|---|---|---:|---:|---:|---:|---:|---:|
| 3,072 | 20 / 2 / 7 | .32062 | .32137 | .32949 | .40713 | +.00812 | +.00427 |
| 448 to 1,536 | 9 / 5 / 5 | .38104 | .38180 | .38040 | .45590 | −.00140 | −.00028 |

Each group mean weights its binary, multiclass and regression tasks
equally. For the last column retain each dataset's original full-panel
weight. For example, each of the two long multiclass datasets contributes
1 / (3 × 7) of its own gain. Add those contributions across tasks.
The two rows sum to +.003998 before rounding. Varied beat Fixed on
both seeds for 25 of the 29 long datasets and 3 of the 19 shorter
ones. Only two long datasets are multiclass. The groups also differ
in difficulty and features.
This comparison cannot isolate the effect of length on its own.

## Why count minority examples separately?

On 16 binary datasets the smaller class accounts for under 20% of
the labels. We measure the share of its query examples found and the
share of majority examples flagged in error. The usual decision picks
the class with the larger probability. The [threshold experiment](context-cutoffs.md)
shows what happens when we reserve some labels to set a cutoff.

A different question is whether a model can find more minority cases
when everyone has the same number of review slots. For each dataset
multiply its query count by its minority share in the labeled context.
Round to the nearest integer, with halves up, and require at least one.
This gives 1,534 places across 15,922 questions. Rank by minority
probability. At a boundary tie give every tied case the same fractional
chance of filling the remaining places. Never use query labels to
set the capacity. Compute rates within each dataset before averaging.

| Model | Default recall | Default false alarms | Average precision | ROC AUC | Recall at capacity | False alarms at capacity |
|---|---:|---:|---:|---:|---:|---:|
| Start | 15.19% | 0.86% | .38733 | .79124 | 40.13% | 6.22% |
| Fixed | 14.86% | 0.97% | .38508 | .79347 | 40.30% | 6.22% |
| Varied | 16.77% | 1.05% | .38913 | .79860 | 40.37% | 6.20% |
| Released TabICLv2 | 27.81% | 1.38% | .46714 | .82562 | 47.41% | 5.52% |

Varied gained 1.91 percentage points of recall over Fixed at the
default decision. With matching capacity the gain was just 0.07 points
(95% interval −0.79 to +1.10). At that capacity the release exceeded
Varied's mean recall across seeds on 14 of 16 datasets and beat both
seeds individually on 11. Its advantage over the mean was 7.05 points
(+3.26 to +12.05). The remaining gap includes how well
the model orders candidates. A single increasing remapping of scores
within a dataset cannot improve that order.

The ranking analysis is exploratory. Intervals use the same paired
resampling principle on these 16 datasets without multiple-comparison
adjustment. Average precision sums precision times the increase in
recall over distinct scores. ROC AUC counts the share of minority and
majority pairs ordered correctly, with half credit for ties.

## Regression uncertainty

| Model | Coverage of nominal 90% interval | Mean normalized width |
|---|---:|---:|
| Start | 91.82% | 1.609 |
| Fixed | 91.51% | 1.592 |
| Varied | 89.67% | 1.461 |
| Released TabICLv2 | 90.33% | 1.161 |

For each regression dataset divide the mean distance between the 5th
and 95th percentiles by the standard deviation of its query targets.
Average over datasets, then seeds. Relative to Fixed, Varied reduced
both width and coverage on all 12 datasets when averaging the two
seeds. Three already fell short of 90% coverage under Fixed. On
dataset 4 coverage fell from 83.20% to 79.48%. The average moved
closer to 90% while these cases got worse. The release produced
narrower intervals on average at similar overall coverage.

## What to try next

Compare one pass over **new synthetic problems** with the pass over
familiar problems. Keep the original starting weights, schedule,
task order, class counts and evaluation fixed. Check supply and
difficulty first. The [inventory audit](scale-stock.md) shows why
drawing the remaining entries from the old bank is insufficient.
Record changes in the realized data distribution alongside the scores.
A new bank can change several properties even when the recipe stays fixed.

## Replay the evidence

With NumPy installed, run the following in this directory.

```bash
python context_results.py
python context_ranking.py
```

These programs verify their input hashes. They read the original
[control errors](outcomes/errors.csv), [starting errors](context-catalog/repeat-errors.csv),
[trial errors](context-catalog/context-errors.csv), [diagnostics](context-catalog/context-diagnostics.csv)
and [ranking metrics](context-catalog/context-ranking.csv). A separate
implementation reproduced all three paired estimates, both context
subsets and the diagnostic means. A second calculation using sorted
cutoffs and standard ranking metrics agreed across all 112 dataset
and predictor pairs.

### Rebuild from private predictions

From the repository root, use the verification environment with the
original local panel, the four runs on revision `f60ed030`, the corrected
repeat and the approved official reference. Set `TABLES` to the local
development directory. This step uses no provider. It replays every
prediction in each saved report against the same questions. The export
also compares class vocabularies, query order and split digests for all
seven predictors. Keep the source tables, per-row predictions and run
directories private.

```bash
set -eu
DOC=docs/verification/issue367/tabicl
ROOT=outputs/issue367-tabicl
export PYTHONPATH="$PWD/$DOC:$PWD/scripts/mixture366:$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scores=$(mktemp -d)
for policy in fixed varied
do
  for letter in a b
  do
    key="v2-context-$policy-$letter"
    args=(--run "$ROOT/paper-$key" --tables "$TABLES"
          --out "$scores/$key-dev-1.json"
          --private-queries "$scores/$key-private-1.json")
    python -BP -m mixture367.tabicl_transfer "${args[@]}"
    python -BP -m mixture367.tabicl_transfer "${args[@]}" --verify
  done
done
paths=(--runs "$ROOT" --tables "$TABLES" --scores "$scores")
python -BP "$DOC/context_outcomes.py" "${paths[@]}" --out "$scores/report"
python -BP "$DOC/context_ranking.py" export "${paths[@]}" \
  --out "$scores/report/context-ranking.csv"
for name in errors diagnostics ranking
do
  cmp "$scores/report/context-$name.csv" "$DOC/context-catalog/context-$name.csv"
done
```

Use the same CPU inference environment when checking exact decimals.
The [training plan](context-training-plan.md) and [time and memory audit](context-history.md)
cover the independent input checks and the raw training reports.
