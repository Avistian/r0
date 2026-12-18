# Do predictions improve on binary tasks with infrequent classes?

We [increased both binary and categorical coverage](task-inputs.md).
On 11 of the 29 binary development datasets, at least one predictor
is categorical and the less common class occurs on fewer than 20%
of the labeled rows. Within this group, a good predictor might gain
by giving the common class more accurate probabilities, by recognizing
members of the smaller class or both.

## Measurements

Use the [same development predictions](source-results.md) at the final
checkpoint on each seed. The [local check](binary_transfer.py) verifies
the order of the classes and queries, recomputes each original Brier loss
and checks its context-only baseline. The class with fewer labeled rows
is the positive class. Take the first class in a tie. Its identity stays
fixed when its proportion changes between context and queries.

Report three metrics on each dataset and take simple means across
datasets. Keep the two seeds separate until the scores are computed.
The same predictions are used for each measure.

- **Skill** uses Brier loss summed over both classes. A score of zero
  matches the predictor that always returns context class frequencies.
- **ROC AUC** measures the fraction of positive and negative pairs in
  the correct order. Ties count half.
- **Average precision** gives each distinct score one threshold. Weight
  precision at that threshold by its recall increase. A constant score
  gives the query prevalence of the positive class.

For the comparison on all 29 binary datasets and on the 11 with both
properties, split the skill difference by the true class of each query.
Let C be the Brier loss of the context frequencies and A and B be two
predictors' Brier losses. Then

```text
skill(A) − skill(B) = 2 C (B − A) / ((C + A) (C + B))
```

Sum the Brier errors separately on each class and divide each total by
the full query count. Multiply each class difference by the same factor
in this formula. The two parts add up exactly to the overall change on
each dataset and seed. They account for the original frequency of each
class. The average precision measure separately checks ranking when
positive cases are scarce.

Compute 95% intervals over 10,000 resamples of whole datasets within
each group. Each draw keeps both seed effects together. These intervals
are descriptive, conditional on the training draws. The groups overlap,
and they come from the same development data we have already analyzed.
The [full comparison](screen-plan.md) keeps the original task weights.

## Original three source mixtures

On all 29 binary datasets, the original training mix trailed released
TabICLv2 by .08160 skill. Errors on the minority accounted for .04119
of this difference, even though this class occupied only 21.5% of
queries on average. Errors on the other class accounted for .04041.
The [aggregate scores](binary-transfer-base.json) use a single prediction
per query from each model.

| Model | Binary skill | ROC AUC | Average precision | Skill on the 11 | AUC on the 11 | Average precision on the 11 |
|---|---:|---:|---:|---:|---:|---:|
| Released TabICLv2 | .24284 | .83779 | .59531 | .14990 | .79033 | .40663 |
| Four sources | .16124 | .80113 | .52945 | .09463 | .74245 | .35228 |
| 45% Native | .16395 | .79812 | .52786 | .09474 | .73619 | .35392 |
| History and Nine-wide | .16056 | .79055 | .52278 | .08989 | .72219 | .34253 |

Among the 11 categorical datasets with minority support below 20%,
the less common class occupied 10.7% of queries on average. For both
alternative mixtures and both seeds, predictions on this class got
worse while predictions on the other class improved. The effects almost
canceled out at 45% Native. Both blends had lower AUC on this group
than the four-source control.

| Change on the 11 | Minority contribution A / B | Other contribution A / B | Skill change | Paired 95% interval |
|---|---:|---:|---:|---:|
| Four sources minus released | −.02279 / −.02900 | −.03145 / −.02731 | −.05527 | [−.12397, −.01424] |
| 45% Native minus four sources | −.00437 / −.00941 | +.00045 / +.01355 | +.00011 | [−.00373, +.00340] |
| History and Nine-wide minus four sources | −.01746 / −.00790 | +.01180 / +.00409 | −.00474 | [−.01713, +.00438] |

The [training audit](task-inputs.md) found only 32 original binary
training windows with both explicit categories and a minority share
below 20% in two runs combined. This makes the new draw worth testing.
The old contrasts alone cannot tell us whether the low exposure caused
the deficit.

## Reproduction

Use local [development paths](replay-windows.md). Keep per-query
predictions private. With the new training runs, use `--mixes 10000 typed`
for the large models and `--mixes 10000 typed codes` for the local small
models with `--scale cpu`. Use a fresh output file for each comparison.

```bash
python "$doc/binary_transfer.py" --root "$OUT" --tables "$TABLES" \
  --reference "$BASE/reference.json" --scale paper --mixes 10000 native45 history-nine \
  --out "$OUT/binary-transfer-base.json"
```
