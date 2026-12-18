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
below 20% in two runs combined. The [new graphs](graph-training.md)
supplied 3,152 such windows per run.

## What did more exposure change?

The [new predictions](binary-transfer-typed.json) improved average
binary skill on both seeds, but the gain came entirely from the
more common class. The signed contributions below add to the skill
change before rounding. Every change compares graph-only training with
the original four-source mix.

| Development datasets | Minority contribution | Other contribution | Skill change | Paired 95% interval |
|---|---:|---:|---:|---|
| All 29 binary | −.00829 | +.01059 | +.00229 | [−.00564, +.00973] |
| 11 with categories and imbalance | −.01469 | +.00800 | −.00670 | [−.02229, +.00374] |

On the 11 datasets the minority contribution was negative for each
seed (−.01545 and −.01393). Its paired mean interval was
[−.02589, −.00648]. The new models scored .08793 in skill, .74910
in ROC AUC and .35111 in average precision. The mean AUC rose by
.00665, with interval [−.00101, +.01524]. Separating two examples of
different classes more often can coexist with assigning worse
probabilities to individual minority examples. This is one reason to
inspect a probability loss alongside ranking and [recall](graph-results.md).

The new graph draw changed more than exposure. It included 2,155
binary windows with a high score from a single split and 1,198 with
perfect predictions by that rule. The [subsequent search](matched-search.md)
limited consistently easy tasks using two support-only samples. A
comparison of these two measurements cannot establish the effect
of difficulty alone.

## Reproduction

Use local [development paths](replay-windows.md). Keep per-query
predictions private. Use `--mixes 10000 typed codes` for the local small
models with `--scale cpu`. Use a fresh output file for each comparison.

```bash
python "$doc/binary_transfer.py" --root "$OUT" --tables "$TABLES" \
  --reference "$BASE/reference.json" --scale paper --mixes 10000 native45 history-nine \
  --out "$OUT/binary-transfer-base.json"
```

For the matched study, supply the [selection digest](matched-selection.md).
This binds the per-seed schedule, exposure, generator publication
and model fingerprint to the original decision. The selection digest
does not depend on development predictions.

```bash
set -euo pipefail
doc=docs/verification/issue367/tabicl
export PYTHONPATH="$PWD/scripts/mixture366:$doc:$PWD/scripts/mixture367:$PWD/scripts:$PWD/src"
seal=85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611
args=(--root "$OUT" --tables "$TABLES" --scale paper --reference "$BASE/reference.json" --seal "$seal")
python -P "$doc/binary_transfer.py" "${args[@]}" --mixes 10000 typed \
  --out "$OUT/binary-transfer-typed.json"
python -P "$doc/novel_queries.py" "${args[@]}" --mixes 10000 typed \
  --out "$OUT/unmatched-queries-typed.json"
```

For the complete study, use the same commands with
`--mixes 10000 typed blend more pair search` and new output paths.
