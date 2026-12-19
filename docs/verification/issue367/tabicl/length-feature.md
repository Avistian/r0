# How much does the explicit attention length matter?

On [noisy synthetic examples](control-panels.md), the models trained
at a single length lose much of their skill when given fewer labels.
One hypothesis is that the learned attention scales behave poorly away
from the training length. The following controlled check addresses
that hypothesis. Training, evaluation data and default inference stay
unchanged.

## Intervention

The [query scale](../../../../src/r0/modules/model/lib/tabicl_attention.py)
is a function of both the projected query and the log of the visible
key count. In the [diagnostic forward pass](context_scale.py), replace
that count with 768 in all three column summaries and 12 in-context
attention layers. Keep every key, value, query, mask, class order,
checkpoint and preprocessing operation unchanged. Each forward pass
produces a single prediction per query.

The [independent check](../../../../tests/workflows/test_tabicl_context_scale.py)
uses equal replication of every labeled row. In softmax attention the
four replicas together receive the same weight as their original row
if its logit stays fixed. On the small model, overriding the length at
192 labels reproduces the logits or quantiles from replicating those
192 rows four times, within numerical tolerance. At 768 labels the
override leaves raw outputs exactly unchanged. Tests also check that
the ordinary call still works after a failed intervention.

## Short contexts

The [paired scores](fixed-feature-stress.json) use two separately
trained 10,000-step checkpoints. Each sees 192 labels and predicts the
same 128 queries on each of 144 signal tables and 24 null controls.
The long-context entries stay fixed, with a fresh exact check of one
dense table per task at both lengths.

| Predictor | Ordinary skill | Fixed-length skill | Change | Null, ordinary | Null, fixed |
|---|---:|---:|---:|---:|---:|
| A | .05049 | .03984 | −.01064 | −.14665 | −.15078 |
| B | .05402 | .04148 | −.01255 | −.14472 | −.15045 |

Fixing the length reduced skill by .01160 on average. The paired
95% interval for fixed minus ordinary was [−.01443, −.00886] from
10,000 bootstrap resamples within task and mechanism, keeping both
seeds together. Every signal family had a lower mean on both seeds.
Only 29 of 144 signal tables improved on both. The ordinary length
input helps in this setting. Overriding it cannot explain away the
gap between short and long contexts. A training experiment that varies
the context size would ask a different question.

## Reproduce the short-context check

Use the [control predictions](control-panels.md) and their matching
checkpoints and [environment](replay-windows.md). Keep reports with
individual predictions in the private analysis folder. Use fresh paths.

```bash
doc=docs/verification/issue367/tabicl
for letter in a b
do
  run="$OUT/../paper-v2-10000-$letter"
  while test -d "$run/continuation"; do run="$run/continuation"; done
  python -u "$doc/context_scale.py" --root "$OUT" --run "$run" \
    --letter "$letter" --part stress
done
python "$doc/context_scale.py" --root "$OUT" --part stress \
  --out "$OUT/fixed-feature-stress.json"
```

## Does the length feature explain the gap on real development data?

Keep all of the original labels visible. Change only the length value
used by the attention scale to 768. On the [48 development datasets](fixed-feature-dev.json)
the average change was +.00064 with paired 95% interval [−.00080,
+.00195]. Seed A changed from .34280 to .34421 and B from .34322 to
.34310. Binary and multiclass skill rose slightly on both seeds and
regression skill fell on both. This intervention leaves most of the
.08924 gap to the reference. It also hurts at shorter contexts, so the
regular length calculation stays in the model.

To repeat, use the same commands as above with `--part dev` and
`--tables "$TABLES"` for both model runs. Use `--part dev`,
`--reference "$BASE/reference.json"` and
`--out "$OUT/fixed-feature-dev.json"` for the final paired comparison.
