# Can output calibration close the gap?

A change in temperature helps little. Even the optimistic score for
separate nondecreasing transformations of each output falls short of
the released single-view predictor. This result narrows the next
question to changes that can improve ordering or use more information.

| Diagnostic on the original 48 datasets | Binary | Multiclass | Regression | Macro |
|---|---:|---:|---:|---:|
| Original corrected repeat | .17003 | .53201 | .34529 | .34911 |
| Temperature 0.9 | .17193 | .53326 | .34529 | .35016 |
| Optimistic monotone limit with answers | .20122 | .57022 | .36969 | .38038 |
| Released TabICLv2 | .24284 | .61500 | .43892 | .43225 |

Use the same [task-balanced score](single-views.md#results) and
the two original seeds. For temperature 0.9, recompute the softmax
on the saved classification logits divided by 0.9. Keep regression
predictions unchanged. This rescoring takes no parameter updates.

## A deliberately optimistic exercise for students

Start with sorted scalar predictions 1, 1, 2, 3 and answers 0, 2, 0, 4.
A nondecreasing function must give equal predictions to the first two
rows. Taking their mean gives 1. The next group has mean 0, which
violates the required ordering. Pool the first three rows to get
2/3 and leave the last row at 4. Mean squared error is 2/3.
The [calculation](context_calibration.py) checks this example and
independently compares adjacent pooling with weighted isotonic
regression on each output in the study.

For each dataset and seed, allow the best squared error obtainable by
a nondecreasing function of each scalar prediction. Map equal scores
to the same value. In regression take the square root of the resulting
mean squared error. For classification treat each probability column
separately, using its indicator for the observed class. Sum the
per-column errors for the Brier score. Allow the mapped probabilities
to sum to any value. Relaxing that constraint can only reduce the
minimum error for this class of column-wise maps.

This calculation **uses the query answers**. It is an upper bound
on that class of recalibration on these rows. It produces no usable
predictor, fitted calibrator or training target. It does not bound a
method that sees other columns, renormalizes across classes, changes
the order of predictions, uses features or retrains the transformer.

The optimistic macro score still trails released TabICLv2 by .05188.
The paired interval for optimistic minus released is [−.07449, −.03137].
It describes the variation across the same development datasets. It
provides no independent estimate of generalization.

## Reproduction

The first command requires only the public losses and NumPy.

```bash
DOC=docs/verification/issue367/tabicl
PYTHONPATH="$DOC" python -BP - <<'PY'
from view_comparisons import DOC, replay

replay(DOC / "context-catalog/calibration-errors.csv",
       "50612635fbcee5683a16578f187ca52993f320600e468781a4820677e813d5c0",
       ("temperature", "monotone"),
       [("temperature", "original", 1), ("monotone", "released", 1)])
PY
```

With the original local reports, private predictions and development
files, recheck query identities, rerun the bound and compare its output
with the published losses.

```bash
set -eu
: "${TABLES:?directory with the original local development datasets}"
DOC=docs/verification/issue367/tabicl
tmp=$(mktemp -d)
PYTHONPATH="src:scripts:scripts/mixture367:$DOC" python -BP "$DOC/context_calibration.py" \
    --root outputs/issue367-tabicl/identity --tables "$TABLES" --out "$tmp/error.csv"
cmp "$tmp/error.csv" "$DOC/context-catalog/calibration-errors.csv"
```
