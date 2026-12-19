# Do binary regrouping and categorical recoding help?

**Keep the original input policy for the source comparison.** On 48 real
development datasets, adding more binary tasks helps binary prediction
and hurts multiclass prediction. The gain from categorical recoding
alone is small enough that the two-seed comparison still includes zero.
A causal generator that introduces new categorical relationships remains
a different experiment.

[What changed in training](task-mix.md) · [Paired scores](treatment-real.json) ·
[Error breakdown](treatment-errors.json) · Training and replay for
[seed A](treatment-learning-a.json) and [seed B](treatment-learning-b.json)

## Same training examples, different observations

Each of the eight models started from scratch on synthetic data. Within
a seed we fixed the initial weights, all 10,000 table identities and their
order, the input rows, the query rows and the optimizer settings. An
individual predictor saw only the examples for its task. Each run used
2,500 global updates and 2,560,000 training query targets. The six changed
runs use the same generator files as the two controls.

Each score below uses one prediction per query. Average over datasets
within task, give each task equal weight, then average the two training
seeds. The predictions from the two seeds always stay separate. Skill is
`(constant loss − model loss) / (constant loss + model loss)`, using
Brier loss for classification and RMSE for regression. Binary AUC measures
the ranking of the predicted probabilities, regardless of calibration.

| Input policy | Binary (29) | Multiclass (7) | Regression (12) | Mean skill | Binary AUC |
|---|---:|---:|---:|---:|---:|
| Original | .14188 | .44665 | .29824 | .29559 | .79243 |
| Extra binary tasks | .14701 | .42930 | .29625 | .29086 | .79812 |
| Recode discrete columns | .14352 | .45361 | .29993 | .29902 | .79295 |
| Both changes | .14939 | .43134 | .29782 | .29285 | .79869 |
| [Released TabICLv2](released.md) | .24284 | .61500 | .43892 | .43225 | .83779 |

The [paired comparisons](treatment_study.py) use exactly the same 40,837
development queries for each case. Each bootstrap draw samples whole
datasets within task and keeps all predictions on each dataset together.

| Compared with original | Gain A | Gain B | Mean gain | Paired 95% interval | Better on both seeds |
|---|---:|---:|---:|---:|---:|
| Extra binary tasks | −.00822 | −.00125 | −.00473 | [−.01159, .00114] | 15/48 |
| Recode discrete columns | .00576 | .00111 | .00343 | [−.00059, .00740] | 9/48 |
| Both changes | −.00352 | −.00195 | −.00274 | [−.00872, .00268] | 20/48 |

With both changes together, binary skill improved by .00751
[.00345, .01188] and multiclass skill fell by .01531 [−.03232, −.00032].
The extra binary tasks came out of the multiclass training examples.
There were only seven multiclass development datasets.

Averaging the two comparisons with and without extra binary tasks gives
a recoding effect of .00271 [.00082, .00485]. The estimate on seed B alone
is .00020. Averaging over the two input encodings gives a binary regrouping
effect of −.00545 [−.01083, −.00019]. The estimated interaction is −.00144
[−.00674, .00408]. All intervals are exploratory. They condition on these
seeds, with no adjustment for multiple analyses or panel reuse.

## How much noise is visible?

Binary regrouping leaves the regression examples intact. The regressors
have separate parameters, gradient normalization and clipping. On CPU a
[test with two precisions and both batch paths](../../../../tests/model/test_tabicl_batch_training.py)
preserves every regression parameter exactly, including after resuming
a checkpoint. The classification weights change as expected.

The A100 runs differ on regression by step 250. At the final step the
binary-only comparison moves real regression skill by −.00294 on A and
−.00104 on B. The runs used separate GPU executions. They include
different A100 variants and different interruption histories. The
training evidence does not establish a single cause for the drift.
Changes of this size cannot reliably distinguish the two input policies.

## Does the tradeoff recur on independent synthetic data?

The [192-table panel](evaluation-mix.md) crosses each task with eight
mechanisms and eight draws. Each evaluation uses 512 labeled context
rows and the same 128 queries. The [paired analysis](treatment-panel.json)
keeps both seeds together and resamples tables within each task and
mechanism 10,000 times. All four policies benefit from the true context
labels on at least 184 of 192 tables on each seed.

| Input policy | Binary | Multiclass | Regression | Mean skill | Mean gain over original | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Original | .38226 | .27856 | .33185 | .33089 | — | — |
| Extra binary tasks | .38441 | .23413 | .32660 | .31505 | −.01584 | [−.01934, −.01225] |
| Recode discrete columns | .39380 | .28527 | .32359 | .33422 | +.00333 | [−.00021, .00691] |
| Both changes | .39508 | .25145 | .32110 | .32254 | −.00834 | [−.01204, −.00456] |

Both experiments with extra binary tasks lose multiclass skill here too.
Recoding alone raises eight-level lookup from .3884 to .4082. All four
policies score below zero on 320-level lookup. The [separate vocabulary
experiment](vocabulary.md) checks whether retaining more categories at
prediction time helps after longer training.

## Reproduce the comparison

Follow the [from-scratch procedure](from-scratch.md) for all four policies
and both seeds. Keep the original run and interruption directories. Supply
the [treatment audits](task-mix.md) and verified validation scores for
both step 896 and step 2,500. Only aggregate outputs belong in the repository.

```bash
doc=docs/verification/issue367/tabicl
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
for letter in a b
do
  python "$doc/treatment_study.py" --root "$OUT" --learning "$letter" \
    --out "$OUT/treatment-learning-$letter.json"
  for policy in 2500 binary categorical combined
  do
    tag="paper-v2-$policy-$letter"
    run="$(dirname "$OUT")/$tag"
    while test -d "$run/interrupted"
    do
      run="$run/continuation"
    done
    python -m mixture367.tabicl_panel --run "$run" --out "$OUT/$tag-panel.json"
  done
done
python "$doc/treatment_study.py" --root "$OUT" --panel --out "$OUT/treatment-panel.json"
cmp "$doc/treatment-panel.json" "$OUT/treatment-panel.json"
python "$doc/treatment_study.py" --root "$OUT" --reference "$BASE/reference.json" \
  --out "$OUT/treatment-real.json"
python "$doc/paper_errors.py" --root "$OUT" --tables "$TABLES" \
  --study "$OUT/treatment-real.json" --reference "$BASE/reference.json" \
  --out "$OUT/treatment-errors.json"
```
