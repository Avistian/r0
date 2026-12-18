# Filling the gaps left by the 64-column graph draw

The [input audit](task-inputs.md) found missing values on 11 of the 48
development datasets and more than 64 inputs on seven. The first
[balanced graph draw](graph-training.md) has neither. The
[earlier generator study](../../issue366/search/strata/paired-results/regression.md)
also found that replacing weak responses removed most hard regression
tasks. Generate **additional** synthetic inputs and retain the original
baselines so we can measure the effect.

## A separate draw with known coverage

The [request policy](../../../../scripts/mixture367/coverage_policy.py)
uses fresh addresses starting at 20,000. Each block of 96 requests
crosses three task types, four width bands and two observation conditions.
There are four requests per combination. Positions determine the task,
class count, width request, categorical columns and their level ceilings,
masking mode, rare-class requirement and difficulty requirement. A new
attempt changes the graph and its random observations within that
position. It cannot change the requested coverage.

| Property | Requests in each 96 | Check on observed data |
|---|---:|---|
| Binary, multiclass, regression | 32 each | Every declared class appears on each labeled window |
| 2–4, 5–24, 25–64, 65–256 features | 24 each | Width stays within the assigned band after removing constants |
| Categorical | 72 | At least one typed column survives, with some all-categorical tables requested |
| Missing inputs | 48 | A missing context value, including in categorical features when present |
| Less than 20% minority in all four contexts | 16 binary | 32 to 612 minority labels out of 3,072 |
| Useful and hard on a context probe | 8 regression | Boosted-tree error reduction at least .02 and below .15 |

The [driver](coverage_draw.py) uses the pinned graph prior to produce
features and responses together. It preserves those responses. The
ordinary graph filter, signal test, target alias checks and training
window checks remain active. Require at least half the labeled feature
vectors to be distinct before and after masking, including in each
training window. This stops random masks turning a handful of repeated
inputs into apparently diverse training examples.

Half the masked requests use independent missingness. The rest make
the probability of a missing cell depend on one always-observed feature,
using the empirical distribution of that feature on the labeled rows.
Each query uses its own observed value and the context fit. Neither
rule uses a target. Mask rates of .004, .025, .10 and .26 are nominal.
The conditional rule leaves one column unmasked. The surviving tasks
can have a different distribution.

## What counts as a hard problem?

Use a 24-tree LightGBM regressor and squared error reduction against
the mean of 614 labeled examples. Score 410 different examples.
The difficulty requirement applies only to designated regression
positions. On all accepted regressions repeat the measurement on a
second disjoint group of 1,024 labeled rows. Retain all second scores,
including cases that become easy or unpredictable. The ordinary
signal filter sees the full context, so this second sample is a
stability check. Actual training queries remain outside selection.
The procedure cannot establish transfer to new datasets.

## Reproduce and inspect

Use the [local generation environment](graph-training.md). The first
96 positions test the policy. Positions 96–479 form a further four
blocks. Each position gets at most 128 proposals. Record all rejections
and report unfilled positions. Keep the results separate from the
10,000-table graph control and the 192 development graphs.

```bash
doc=docs/verification/issue367/tabicl
mkdir -p "$OUT/supplement"
folders=()
for bounds in 0-48 48-96 96-288 288-480
do
  d="$OUT/supplement/supp-$bounds-1"
  folders+=("$d")
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/coverage_draw.py" --upstream "$SRC" --start "${bounds%-*}" \
    --stop "${bounds#*-}" --attempts 128 --out "$d"
done
python "$doc/coverage_receipt.py" --out "$OUT/supplement-audit.json" "${folders[@]}"
```

The [reader](coverage_receipt.py) verifies the proposal sequence,
program identities, episode hashes, category levels, target vocabulary,
window membership, observed missingness and finite packed values.
A successful audit means the recorded examples are usable. The counts
and remaining gaps determine whether they cover the requested cases.
