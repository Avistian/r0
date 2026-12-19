# Can a different cutoff recover the missed cases?

The [corrected draw](context-replay.md) found about 15% of minority
examples on the 16 imbalanced binary development datasets. The released
classifier found about 28%. An ordinary decision selects the most
probable class. If probabilities are too small across the board, moving
the decision boundary could recover cases without changing the model.

We [specified this check](context-threshold-plan.md) before generating any
of these predictions. We used the original 10,000-update models, one at
a time. The released predictor also made a single prediction per query.
We held back a quarter of the labels in each class, rounding down.
Those rows supplied the cutoff. The remaining labels provided the model
context for both the held-back rows and the original questions. Both
decisions below use exactly the same probabilities from this smaller
context. They differ only in which scores count as positive.

| Model | Default recall | Default false alarms | Targeted recall | Targeted false alarms |
|---|---:|---:|---:|---:|
| r0 seed 36701 | 16.23% | 1.07% | 14.49% | 0.88% |
| r0 seed 36702 | 14.83% | 0.81% | 15.00% | 0.72% |
| r0 average | 15.53% | 0.94% | 14.75% | 0.80% |
| Released TabICLv2 | 27.31% | 1.56% | 27.83% | 1.07% |

**The common 1% target left a large recall difference.** The released
model found 13.08 percentage points more minority cases on average
(95% paired interval 5.01 to 23.12). It also flagged 0.27 percentage
points more majority cases (0.12 to 0.46). The achieved false-positive
rates differ, so this cannot establish a recall gap at exactly equal
false-positive rates. Each rate is an average of 16 dataset rates.
Both training seeds travel together in each of 10,000 dataset resamples.
There were 15,922 original questions per predictor. These are exploratory
development results. They leave the prediction rule and recipe unchanged.

## Work one example by hand

Take 227 held-back majority cases. Sort their minority scores in descending
order. Use the second score because floor((227 + 1) / 100) = 2.
If the three highest scores are .73, .52 and .45, a new .53 triggers an
alert. A .52 does not, even if several held-back rows tied there. At most
one of the 227 held-back majority scores exceeds .52. The next group of
questions can have a different rate. When fewer than 99 majority examples
are available, the rule raises no alerts. All 16 datasets had enough.

The cutoff never sees an original question's label. We predict the held-back
examples and set the cutoff before predicting the original questions. The
comparator uses the minority class defined on the original labeled rows.
A replay independently counted held-back majority scores greater than or
equal to each query score and matched every decision rate.

## Reproduce the result

From this directory, run `python context_cutoffs.py` with NumPy. It verifies
[the aggregate table](context-catalog/context-cutoffs.csv) and reports the
paired differences, intervals and means. The private procedure below needs
the same frozen inputs as the [single-view experiments](single-views.md),
the original release environment and both original checkpoint pairs.
Keep the inputs and per-row outputs local. From the repository root, set
`TABLES` to the same local dataset directory and run in the project environment.

```bash
set -eu
DOC=docs/verification/issue367/tabicl
OUT=outputs/issue367-tabicl/identity
export PYTHONPATH="$PWD/$DOC:$PWD/scripts/mixture366:$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
scratch=$(mktemp -d)
for label in a b released
do
  exe=python
  if [ "$label" = released ]; then exe="$OUT/official/venv/bin/python"; fi
  "$exe" -s -BP "$DOC/context_threshold.py" --root "$OUT" --tables "$TABLES" \
    --label "$label" --private "$scratch/$label.json" --out "$scratch/$label.csv"
  hash=$(sha256sum "$scratch/$label.json" | cut -d' ' -f1)
  "$exe" -s -BP "$DOC/context_threshold.py" --root "$OUT" --tables "$TABLES" \
    --label "$label" --private "$scratch/$label.json" --verify "$hash" \
    --out "$scratch/$label-verified.csv"
  cmp "$scratch/$label.csv" "$scratch/$label-verified.csv"
done
python - "$scratch" "$DOC/context-catalog/context-cutoffs.csv" <<'PY'
import csv
import sys
from pathlib import Path

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

root = Path(sys.argv[1])
columns = [read(root / (key + ".csv")) for key in ("a", "b", "released")]
actual = [row for group in zip(*columns, strict=True) for row in group]
if actual != read(Path(sys.argv[2])):
    raise ValueError("the independent table differs")
print("matched 48 dataset and predictor pairs")
PY
```
