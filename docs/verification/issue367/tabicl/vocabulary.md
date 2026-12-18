# Is the vocabulary limit hiding a useful signal?

**The 10,000-step models need more than a larger vocabulary.** A
controlled lookup with 320 categories stays near constant prediction
even when all context levels have distinct codes. With released weights,
the same change produces a measurable improvement.

[Synthetic comparisons](retention-study.json) ·
[Development comparisons](retention-real.json) ·
[Input inventory](evaluation-categories.json) ·
[Earlier small-model results](evaluation-mix.md)

## A lookup where the answer is always present

Each table assigns a random effect to each level. All 320 levels appear in
the 512 labeled rows. Every query uses a known level. Looking up the
target of one matching context row in the relevant column recovers
every answer. [The test](check_retention.py) checks this directly.
This direct lookup is a diagnostic only. The predictor uses the transformer.

The standard packing retains 32 distinct category codes and pools the rest.
On these tables it pools 2,768 of the 3,072 queries. For the intervention,
give every observed level a distinct code at prediction time. Keep
the trained parameters, normalization algorithm, rows, labels and
class order fixed. Also repeat with just the relevant column, removing
the seven independent numerical columns. Only the evaluator knows
which column to keep for that control.

| Context levels | Features | Codes retained | Fresh A and B mean | Released through r0 |
|---|---:|---|---:|---:|
| 8 | 8 | All | .8360 | .9998 |
| 8 | 1 | All | .9872 | .9999 |
| 320 | 8 | 32 | −.0055 | .0239 |
| 320 | 8 | All | −.0062 | .1313 |
| 320 | 1 | 32 | .0006 | .0396 |
| 320 | 1 | All | .0046 | .5165 |

Each entry is the mean of [bounded skill](from-scratch.md) across the same
eight draws per task for binary classification, multiclass classification
and regression. Zero means equal to predicting the context frequencies
or mean, one means perfect predictions here. Each prediction uses
one model. The two fresh runs start from different random weights.
The [released predictor](released.md) uses the two published task-specific
checkpoints in memory with the same r0 computation, at temperature one.
No parameter updates occur in these checks.

With all eight features, the mean change for the new models is −.0007
with a 95% paired interval of [−.0044, .0027]. For the release it is
+.1074 [.0453, .1797]. With just the useful feature the changes are
+.0040 [.0012, .0072] and +.4768 [.3839, .5706] respectively.
The [analysis](retention_study.py) keeps models paired within each
table and resamples whole tables within task 10,000 times.
These numbers apply to a specific synthetic mechanism.

## How often does it matter on the development inputs?

Of 524 explicitly categorical development features, 34 in 10 of the
48 datasets exceed 32 context levels. The extra codes distinguish
12,567 previously pooled cells among 460,142 categorical query cells.
Novel and missing values retain their own input tags. Keeping more
codes also changes the centering and scale of the affected columns.
The [replay](retention_transfer.py) checks the original private scores,
retains the original predictions on the unaffected 38 datasets and
evaluates the modified inputs on the remaining 10.

| Weights through r0 | Original | Retain every level | Wins out of 10 affected |
|---|---:|---:|---:|
| 10,000 updates A | .34280 | .34277 | 4 |
| 10,000 updates B | .34322 | .34180 | 2 |
| Released | .43286 | .43247 | 5 |

Across all 48 development datasets the mean change is −.00073 with
paired 95% interval [−.00211, .00003] for the fresh models and −.00039
[−.00120, .00008] for released weights. Both intervals include zero.
This replay gives no reason to change the packing for the current
source comparison. The gap on 320-level synthetic lookups remains open.

## Reproduce

Use the [local control runs](replay-windows.md), [released through r0](released.md)
and [reference environment](released.md). `ROOT` is the parent of the
private analysis directory `OUT`. A run can have several interruption
directories. Check that the selected final measurement is at 10,000
steps. Use a fresh destination for each prediction file.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
doc=docs/verification/issue367/tabicl
ROOT=$(dirname "$OUT")
for letter in a b
do
  tag=paper-v2-10000-$letter
  run="$ROOT/$tag"
  while test -d "$run/continuation"
  do
    run="$run/continuation"
  done
  python "$doc/check_retention.py" --run "$run" --panel "$OUT/$tag-panel.json" \
    --out "$OUT/retention-$letter.json"
  python "$doc/retention_transfer.py" --run "$run" --letter "$letter" \
    --tables "$TABLES" --root "$OUT"
done
"$VCPU" "$doc/check_retention.py" --released "$OUT/official" \
  --panel "$OUT/paper-v2-10000-a-panel.json" --out "$OUT/retention-released.json"
"$VCPU" "$doc/retention_transfer.py" --root "$OUT" --tables "$TABLES" --letter released
python "$doc/retention_study.py" --root "$OUT" --out "$OUT/retention-study.json"
python "$doc/retention_transfer.py" --root "$OUT" --tables "$TABLES" \
  --reference "$BASE/reference.json" --out "$OUT/retention-real.json"
```
