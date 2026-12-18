# Do arbitrary column and label choices change the answer?

A multiclass table can give a different prediction when its labels are
renamed. On 8,192 synthetic multiclass queries the original 10,000-step
model changed its predicted class **932 times on seed A and 880 times
on B** after undoing the renaming. The released model changed its class
388 times under the same transformation. This test includes exactly one
prediction per representation.

## How often the predicted class changes

All three predictors saw the same 32 synthetic tables per task. The
column check permutes all features, keeping each column's data intact.
The label check leaves all features alone and changes the class names
in the labeled examples. Compare predictions in the original class
order. The [training code check](label-order.md) measures a different
property of the synthetic tasks themselves.

| Check | [10,000 steps A](order-paper-v2-10000-a.json) | [10,000 steps B](order-paper-v2-10000-b.json) | [Released through r0](order-released.json) |
|---|---:|---:|---:|
| Binary, columns permuted | 3.97% | 4.58% | 1.57% |
| Binary, classes renamed | 3.66% | 3.60% | 2.21% |
| Multiclass, columns permuted | 8.86% | 9.96% | 2.66% |
| Multiclass, classes renamed | 11.38% | 10.74% | 4.74% |

The aggregate scores can obscure these changes. Of A's 932 changed
multiclass predictions after renaming, 318 went from correct to
wrong, 300 went from wrong to correct and 314 changed between wrong
classes. B lost 301 correct answers and gained 301. B therefore kept
exactly the same accuracy despite changing over a tenth of the answers.

## Does training reduce this sensitivity?

At 2,500 updates on the **same 10,000-step schedules**, renaming classes
changed 1,932 multiclass answers on [A](order-paper-v2-10000-a-step-2500.json)
and 2,169 on [B](order-paper-v2-10000-b-step-2500.json). Those are 23.58%
and 26.48% of the queries. At the final checkpoint the rates fell to
11.38% and 10.74%. On binary tasks, the corresponding change was from
13.18% and 11.15% to 3.66% and 3.60%. More training reduced sensitivity
under both seeds. The released reference still changes fewer answers.
This comparison cannot isolate the effect of program changes from
differences in the reference model's pretraining.

## How far predictions move

The first four rows give mean total variation in the class probabilities.
For regression compare the mean prediction in units of the original
target scale. The sign check negates the context targets, predicts
and negates the predictions back.

| Check | A | B | Released through r0 |
|---|---:|---:|---:|
| Binary, columns permuted | .03396 | .03868 | .01208 |
| Binary, classes renamed | .02703 | .02466 | .01622 |
| Multiclass, columns permuted | .05699 | .05875 | .01765 |
| Multiclass, classes renamed | .06736 | .06272 | .02774 |
| Regression, columns permuted | .06420 | .05655 | .01863 |
| Regression, signs reversed | .06889 | .06840 | .02442 |

All 96 tables changed column order. The released model has smaller
average changes in all six rows. Its shared architecture still permits
some order dependence, so using the same order and the same queries
for every mixture is important.

## Reproduce the check

Use the [retained 10,000-step checkpoints](replay-windows.md) and
the isolated [released reference](released.md). Give each invocation
a fresh output destination. Use the same offline environment as the
released check for the final command.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
doc=docs/verification/issue367/tabicl
for letter in a b
do
  name=paper-v2-10000-$letter
  run="outputs/issue367-tabicl/$name"
  early="$run"
  while ! test -f "$early/measurement.json" && test -d "$early/continuation"
  do
    early="$early/continuation"
  done
  python "$doc/order_study.py" --root "$OUT" --run "$early" --pool "$S1" \
    --label "$name-step-2500" --out "$OUT/order-$name-step-2500.json"
  while test -d "$run/continuation"
  do
    run="$run/continuation"
  done
  python "$doc/order_study.py" --root "$OUT" --run "$run" --pool "$S1" \
    --label "$name" --out "$OUT/order-$name.json"
done
"$OUT/official/venv/bin/python" -s -B "$doc/order_study.py" --root "$OUT" \
  --run "$run" --pool "$S1" --label released --out "$OUT/order-released.json"
```

The [study](order_study.py) pins the order of the 96 synthetic
validation tables from block 94. Each of the four original sources
contributes eight examples per task. The first prediction for each
scratch model must reproduce all twelve recorded validation means.
The released predictor uses the original frozen weights through the
r0 inference path. Each predictor has to keep the same weight digest
before and after the check.

For each table, seed a NumPy generator with `[36747, position]` starting
at zero. First permute the feature order, including all values and
missingness flags in both context and query. Then return to the original
features. For classification apply one random cycle to the class labels
without moving the row IDs. Undo it on the probabilities before
comparing predicted classes. For regression negate the targets and
restore the original sign on the predictions. Keep the two changes
separate. No predictions are averaged.

Probability movement is the mean total variation distance, half the
sum of absolute changes across classes. Regression movement is the
mean absolute change divided by the original target scale. The check
covers one transformation of each type per table. It cannot certify
invariance for all permutations.

## Extend the check to corrected recipes

We added this diagnostic after seeing the original results and three
new halfway comparisons. Apply the same transformations and queries
to both final predictors of each corrected recipe. For each task and
seed report how often the predicted class changes and how far the
probabilities move. For regression report movement relative to the
target scale. The table order, seeds for the transformations and
block 94 stay fixed. They are part of the training monitor. Keep the
[development ranking](matched-plan.md) independent of these results.

With the same environment as above, supply the final exported run
folders and the original source pools for the monitoring examples.
The [script](order_study.py) verifies the saved model fingerprint,
schedule, step count and the original validation means on all twelve
task and source combinations before saving each result.

```bash
set -euo pipefail
for mix in typed blend more pair search
do
  for seed in a b
  do
    label="paper-v2-$mix-$seed"
    run="$(dirname "$OUT")/$label"
    while test -d "$run/continuation"; do run="$run/continuation"; done
    python "$doc/order_study.py" --root "$OUT" --pool "$S1" \
      --run "$run" --label "$label" --out "$OUT/order-$label.json"
  done
done
```

## What changed across the six mixtures?

The [development leader](matched-results.md) still changed **2,119 of
16,384 multiclass answers (12.93%)** when we renamed the classes.
In 662 cases a correct answer became wrong, in 687 the reverse
happened, and in 770 the model switched between wrong classes. That
is 25 more correct answers overall. Mean multiclass skill fell by
.00044 because that score also depends on the probability assigned
to the correct class. A small score change can hide many different
answers.

Each row below averages the two final seeds. The first four columns
show how often the predicted class changed. The last two show mean
absolute movement in regression predictions in units of the original
target scale. The released model contributes one prediction per
query in each representation. Follow the seed links for probability
movement, flip counts and skill before and after each change.

| Recipe and records | Binary columns | Binary names | Multiclass columns | Multiclass names | Regression columns | Regression sign |
|---|---:|---:|---:|---:|---:|---:|
| Original equal [A](order-paper-v2-10000-a.json) [B](order-paper-v2-10000-b.json) | 4.27% | 3.63% | 9.41% | 11.06% | .06037 | .06865 |
| All graphs [A](order-paper-v2-typed-a.json) [B](order-paper-v2-typed-b.json) | 5.92% | 3.93% | 13.27% | 13.65% | .07826 | .08767 |
| Matched equal [A](order-paper-v2-blend-a.json) [B](order-paper-v2-blend-b.json) | 5.12% | 3.37% | 11.43% | 11.89% | .06083 | .07123 |
| Native-heavy [A](order-paper-v2-more-a.json) [B](order-paper-v2-more-b.json) | 5.30% | 3.26% | 12.20% | 12.37% | .05982 | .07371 |
| History + Nine-wide [A](order-paper-v2-pair-a.json) [B](order-paper-v2-pair-b.json) | 5.46% | 3.83% | 12.74% | 13.89% | .06360 | .07046 |
| Search challenger [A](order-paper-v2-search-a.json) [B](order-paper-v2-search-b.json) | 5.39% | 3.44% | 11.96% | 12.93% | .05983 | .07087 |
| [Released through r0](order-released.json) | 1.57% | 2.21% | 2.66% | 4.74% | .01863 | .02442 |

The original equal mixture had the lowest multiclass flip rates
among the six trained here. The selected recipe performed better on
the real development datasets. None of our six approached the released
model's multiclass stability. For the next training comparison, keep
these checks alongside development skill and vary one training choice
at a time. This experiment alone cannot tell whether more updates,
different data or a change to the model would close the gap.
