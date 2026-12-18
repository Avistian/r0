# Can correcting the mean and spread close the gap?

At 10,000 updates the [fresh learner](window-results.md) scores .3430.
Even with a different, perfectly informed linear correction on each
dataset, the score could reach only **.3474**. Released TabICLv2 scores
.4323 with its original predictions. A bias and scale correction could
account for at most 4.93% of this gap in mean skill. The remaining gap
persists on all three tasks.

[Paired results](loss-bound-10000.json) · [Calculation](loss_bound.py) ·
[Prediction checks](paper_errors.py)

| Task | Datasets | Original mean | Upper bound | Released | Bound minus released, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Binary | 29 | .1612 | .1693 | .2428 | −.07357 [−.12203, −.03507] |
| Multiclass | 7 | .5211 | .5236 | .6150 | −.09136 [−.13966, −.04858] |
| Regression | 12 | .3467 | .3493 | .4389 | −.08960 [−.12484, −.05705] |
| Equal weight across tasks | 48 | .3430 | .3474 | .4323 | −.08484 [−.11027, −.06187] |

On the 16 binary datasets with less than 20% minority share in context,
the bound moves the two-seed mean from .1005 to .1114. Released TabICLv2
scores .1853 there. For the other 13 binary datasets the corresponding
values are .2360, .2405 and .3137. The paired intervals use the same
resamples of whole development datasets within each task as the
[main comparison](window-results.md). They condition on these seeds.

## Calculation

For each table let `y` be the vector of targets or matrix of one-hot
labels, and `p` the original point predictions or class probabilities.
Center both on their column means. Let `s` be the ratio of the centered
prediction norm to the centered target norm. Define `r` as the cosine
between the two centered arrays, using zero if the prediction is
constant. Let `b²` be the squared difference of the mean vectors divided
by the within-query target variance. Sum squared errors across classes
and average across rows. The normalized squared error is

```text
MSE / variance = (1 − r²) + (s − r)² + b².
```

An independent offset for each column can remove the mean difference.
A single multiplier shared by the columns can remove the second term,
even if that requires reversing the sign. Any such adjustment leaves at
least `1 − r²`. For constant predictions the residual is one. This
optimistic calculation even allows invalid probabilities. Divide by the
original normalized error to get the fraction of loss left, taking a
square root for regression. Skill uses the same context constant as the
main evaluation. A perfect prediction retains skill one.

The calculation uses the saved error components and verifies the identity
against the original losses for every dataset. It creates no modified
development predictions and fits no calibration parameters. A least squares
[check on synthetic inputs](../../../../tests/workflows/test_tabicl_loss_bound.py)
covers binary, multiclass, regression, constant and reversed predictions.
The bound applies only to the stated transformation. A different ordering
of rows, nonlinear calibration, changes to class-specific slopes or a
different learner could change the result.

## Local reproduction

Use the paths in the [replay guide](replay-windows.md). Keep the original
query files local. Only the aggregate summary is published here.

```bash
python "$doc/loss_bound.py" --mix 10000 --root "$OUT" \
  --reference "$BASE/reference.json" --tables "$TABLES" \
  --out "$OUT/loss-bound-10000.json"
cmp "$doc/loss-bound-10000.json" "$OUT/loss-bound-10000.json"
```
