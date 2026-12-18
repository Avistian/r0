# How often does a single input explain a binary label?

The [separate graph panel](graph-holdout.md) contains binary tasks that
several methods find much easier than real ones. An
[existing check](../../../../scripts/mixture367/context_screen.py)
rejects a feature that is a one-to-one encoding of the classes. It
allows legitimate classification boundaries. For example, a continuous
variable can have 700 values with little overlap between classes.
Measure the prevalence of simple boundaries before interpreting any
effect of the [larger training draw](graph-training.md).

## Scope fixed before measuring these splits

Fit one decision stump per binary task, using only the labeled context.
The rule sees the original feature types and uncapped category levels.
The two leaves must each contain at least eight labeled examples.
Minimize context Brier loss over these splits.

- On a numeric feature, split between consecutive distinct values.
- On a categorical feature, order observed levels by the fraction of
  context examples with the second label. Split between distinct rates,
  keeping tied rates together. The choice can combine several levels
  on either side. It does not depend on category names.
- On an incomplete column also try separating missing from observed.
  For value splits, missing or unseen category inputs get the overall
  context frequency. A split on missingness treats an unseen category
  as present.

Predict a probability using each leaf's class frequency. When no rule
improves on the constant, return the constant. Break ties deterministically
by column order and then by split order. This diagnostic can overfit its
context, especially with many levels. Use only its performance on the
actual queries to characterize predictability. Query labels enter the
score after the rule and both leaf probabilities have been chosen.

Report Brier [skill](window-results.md), its median and the share of
tasks at or above .80. A skill of .80 means a loss at most one ninth of
the context-only constant's loss. Report zero query errors separately.
Repeat on the subset with categorical features and a minority share
below 20% in support. Give each binary window equal weight. Do not treat
multiple windows of one table or overlapping training seeds as
independent trials.

Use each of the 29 real development tasks at its original context
length. For a separate length check take the first 768-row support of
those with 3,072 labels using the [existing partition](feature-use.md).
Keep all original queries. Use one view per graph in the synthetic
development panel and four per physical training table. These groups
have different tasks and difficulties. The comparisons are descriptive.
Neither source membership nor the training schedule depends on the scores.

## How often was one variable enough?

| Binary tasks or windows | Count | Mean skill | Median | At least .80 | Zero error |
|---|---:|---:|---:|---:|---:|
| [Real development](binary-signal-real.json) | 29 | .06457 | .06117 | 0 | 0 |
| Same tasks with 3,072 labels available, using 768 | 20 | .05400 | .05145 | 0 | 0 |
| [Graph development](binary-signal-held.json) | 64 | .26541 | .09493 | 7 | 5 |
| [Revised graph pilot](binary-signal-pilot.json) | 512 | .27036 | .13385 | 65 | 37 |
| [Original four sources A](binary-signal-a.json) | 3,612 | .31093 | .21187 | 441 | 238 |
| [Original four sources B](binary-signal-b.json) | 3,480 | .30620 | .21458 | 402 | 203 |

The original draw had 843 of 7,092 binary windows at or above .80
(11.9%). The revised pilot had 65 of 512 (12.7%). Of those 65 rules,
56 split on a numerical variable and nine grouped category levels.
The original adapters stored many categorical features as numbers.
The [origin check](origins.md) explains why the rule type alone
cannot recover how the variable was generated.

With both categorical features and a minority share below 20%, the
average skill was .01091 on 11 real tasks and .00412 on eight real
tasks at 768 context rows. It was .30257 on 15 development graphs
and .30674 on 100 revised pilot windows. In those 100 windows, 19
reached .80 and ten were perfect. The original seed A and B cohorts
had only 20 and 12 such windows respectively, with none reaching .80.

The new design changes how often learners see categorical features
and minority classes together. This early sample still has a similar
fraction of very simple binary problems. This check leaves open
whether the remaining problems reward combining multiple features.
The full development comparison uses all tasks, including the easy ones.

## Reproduce

Use the [local paths](task-inputs.md) and run after the input audit.
The script writes only aggregate counts, scores and input identities.

```bash
for part in real held pilot a b
do
  python "$doc/binary_signal.py" --root "$OUT" --tables "$TABLES" \
    --reference "$BASE/reference.json" --pool "$S1" --cohort "$part" \
    --out "$OUT/binary-signal-$part.json"
done
```
