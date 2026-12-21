# Do repeated rows explain the gains?

**All 40,000 training views were distinct, even ignoring row and
column order.** Within individual views, 1.76% of query rows had the
same encoded features as a labeled row. We found a higher rate in
the separate synthetic monitors and in the local development data.
I rechecked learning on queries without an exact match. These
sensitivity checks came after the [architecture decision](medium/README.md).

## A stronger whole-table check

The first [audit](uniqueness.md) preserves column order and the
context/query boundary. The [second audit](overlap.py) drops all
labels, IDs, task information and that boundary. It normalizes signed
zero, sorts the 32-bit feature values in each row, then sorts the
rows and fingerprints the result. Even permuting the columns
*differently in every row* leaves this key unchanged. Such a key
can group genuinely different tables, so any hits would need review.

There were [40,000 different training keys](medium/overlap.json),
96 different monitor keys and no match between sets. This rules
out the specified permutations on the input sample. It cannot
establish 50 million distinct tables or functions.

## A match inside one table

For this check column order matters. Compare the complete prepared
feature vector of each query with the vectors in its own labeled
context. Count the query once if **any** row matches, regardless of
its label. The raw column counts those matching queries with at
least one exact match in the compact source values and type tags
before encoding. The final column requires the same prepared target
as well as the same prepared features.

| Split and task | All queries | Feature matches | Also raw | Also same target |
|---|---:|---:|---:|---:|
| Training · binary | 3,414,016 | 71,844 | 55,889 | 69,513 |
| Training · multiclass | 3,412,992 | 55,765 | 54,276 | 46,403 |
| Training · regression | 3,412,992 | 52,357 | 52,234 | 17,151 |
| **Training total** | **10,240,000** | **179,966** | **162,399** | **133,067** |
| Monitor · binary | 8,192 | 1,746 | 1,746 | 1,738 |
| Monitor · multiclass | 8,192 | 887 | 887 | 740 |
| Monitor · regression | 8,192 | 825 | 825 | 519 |
| **Monitor total** | **24,576** | **3,458** | **3,458** | **2,997** |

The 5,381 affected training views had disjoint row IDs. Re-encoding
each affected view from its archived source reproduced every input
byte. Of the 179,966 matching training queries, 17,567 became matches
only after encoding. Most of those were binary (15,955). The
[encoder](../../../src/r0/modules/model/lib/tabicl.py) can give
different values the same representation, for example when it uses
a neutral value for rare and unseen categories. This check does not
identify a unique cause for each match.

An exact match can arise naturally on discrete data. Several labeled
rows with the same predictors can have different targets. Even one
matching label does not mean a lookup rule could select it correctly.
For 46,899 training queries with repeated features, no context row
with those features had exactly the same prepared target. This count
includes 35,206 continuous regression queries, for which near-equal
targets could still be useful.

## What changes on the real development panel?

I replayed [private predictions](unseen_dev.py) for the 5,000 and
10,000 step checkpoints. I kept all 48 development datasets and
excluded 2,390 of 40,837 queries (5.85%) whose encoded feature vector
occurred in the same context. The subset contains 24,814 binary,
4,366 multiclass and 9,267 regression queries. I recalculated the
context-only constant's error on those same queries. Each dataset
retained its original weight within its task. The [two seeds](medium/unseen-dev.json)
were scored individually, then averaged.

| Layout | All queries at 10k | Unmatched at 5k | Unmatched at 10k | Unmatched gain |
|---|---:|---:|---:|---:|
| A · Control | 0.33874 | 0.30957 | 0.32987 | +0.02029 |
| B · Interleaved | 0.33983 | 0.31288 | 0.33238 | +0.01950 |
| C1 · Latent rows | 0.34107 | 0.31434 | 0.33246 | +0.01812 |

The absolute scores fall. The gains from longer training remain
positive on both seeds for all three layouts. The difference between
C1 and B falls to 0.00008. Selection used the full development
sets throughout. This check cannot establish which architecture
would win on new datasets.

## What changes on the synthetic monitors?

Of 96 independent tables, 22 contained at least one query with a
matching context vector. Two binary tables and one regression table
had matches for all 256 queries. All 3,458 matching queries already
had a match before encoding. None of the 96 tables shared an input
fingerprint with a training view.

The [extra CPU check](unseen.py) uses the same final weights and
shuffles as the original test. It first reproduces the full FP32
metrics exactly. It then scores 21,118 unmatched queries across 93
tables and separately scores the 74 tables where all queries lack a
match. Both use a mean across tables for error and median across tables
for prediction spread. The different table counts prevent treating
either subset as a repeat of the predeclared 32-per-task gate.

The table gives ranges over all six checkpoints. “No matches” uses
only the tables with no feature match anywhere in their queries.
Errors are Brier scores for classification and RMSE in units of the
context standard deviation for regression.

| Query subset | Task | Tables | Correct labels | Shuffled | Constant | Spread |
|---|---|---:|---:|---:|---:|---:|
| Unmatched | Binary | 30 | 0.216–0.221 | 0.467–0.473 | 0.465 | 0.264–0.275 |
| Unmatched | Multiclass | 32 | 0.435–0.443 | 0.730–0.735 | 0.719 | 0.417–0.429 |
| Unmatched | Regression | 31 | 0.437–0.453 | 1.038–1.053 | 1.039 | 0.917–0.941 |
| No matches | Binary | 23 | 0.234–0.243 | 0.458–0.461 | 0.451 | 0.263–0.273 |
| No matches | Multiclass | 24 | 0.446–0.454 | 0.715–0.721 | 0.709 | 0.377–0.392 |
| No matches | Regression | 27 | 0.413–0.436 | 1.009–1.026 | 1.010 | 0.916–0.939 |

Every [model and task](medium/unseen.json) still exceeds both
the original error margins and the minimum prediction spread on
both subsets. Exact lookup of matching rows cannot explain the
entire improvement. Near matches and repeated mechanisms remain
possible. For future campaigns record these counts separately
from total views and unique sources.

## Reproduction

Use the [private replay inputs and environment](longer-replay.md).
Use a fresh `TEMP` directory and the original `LAB` directory with the
prepared cache, source files, returned weights and local predictions.
The optional worker count for the synthetic replay can range from
one to six. These commands run on CPU.

```bash
python "$V/overlap.py" --pool "$LAB/synthetic" --cache "$LAB/prepared" \
  --out "$TEMP/overlap.json"
python "$V/unseen.py" --root "$LAB" --workers 6 --out "$TEMP/unseen.json"
python "$V/unseen_dev.py" --eval "$LAB/eval" --tables "$TABLES" \
  --out "$TEMP/unseen-dev.json"
for f in overlap unseen unseen-dev
do
  cmp "$TEMP/$f.json" "$V/medium/$f.json"
done
```

Check the underlying match operations on a small example without
any training data or model weights.

```bash
PYTHONPATH="$V:$PYTHONPATH" python - <<'PY'
import numpy as np
import torch
from overlap import key, matches
from unseen import novel
from thresholds import choices

# A query with the same predictors as a labeled row and a different label.
x = np.arange(1024 * 3, dtype="<f4").reshape(1024, 3)
x[768] = x[0]
expected = np.arange(256) == 0
assert np.array_equal(matches(x), expected)
assert np.array_equal(novel(torch.from_numpy(x)[None], 768).numpy(), ~expected)
labels = np.arange(1024, dtype="<f4")
assert not matches(np.column_stack((x, labels))).any()
labels[768] = labels[0]
assert np.array_equal(matches(np.column_stack((x, labels))), expected)
# Reorder both axes, including across the split.
permuted = x[::-1, ::-1].copy()
assert key(x) == key(permuted)
permuted[0, 0] += 1
assert key(x) != key(permuted)
x[768, 0] = -0.0
assert np.array_equal(novel(torch.from_numpy(x)[None], 768).numpy(), ~expected)
x[768, 1] = np.inf
try:
    novel(torch.from_numpy(x)[None], 768)
except ValueError:
    pass
else:
    raise AssertionError("nonfinite predictors accepted")

for rare in (0, 1):
    p = np.array([[0.10, 0.90], [0.11, 0.89], [0.9, 0.1]])
    label, result = choices([1 - rare] * 9 + [rare], [0, 1], p if rare == 0 else p[:, ::-1])
    assert label == rare
    assert result["default"].tolist() == [False, False, True]
    assert result["context"].tolist() == [False, True, True]
print("row, column, label, signed zero, nonfinite and both class orders checked")
PY
```
