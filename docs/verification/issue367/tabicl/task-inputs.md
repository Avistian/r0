# Which combinations reach the learner?

The [original control](window-results.md) supplied the learner with
7,092 binary windows across two 10,000-step training runs. Only 244
of those windows had an explicitly categorical column. In the revised
[384-table draw](graph-diversity.md), 384 of 512 binary windows
include one. The new draw also keeps category types on the generated
features. This changes their preprocessing.

## Exposure by task

Counts below are training windows, with repeated exposure to the same
source across seeds included. On development data they are datasets.
A categorical window contains at least one explicitly typed categorical
column. The next column also counts categorical nodes delivered as
numbers. The last column is a share of all input columns across the
group, so a wider table contributes more. Each row describes the inputs
of one task.

| Population | Task | Inputs | Categorical | Including numeric codes | Explicitly categorical columns |
|---|---|---:|---:|---:|---:|
| Original A + B | Binary | 7,092 | 244 (3.4%) | 4,316 (60.9%) | 1.0% |
| Original A + B | Multiclass | 43,608 | 1,696 (3.9%) | 24,212 (55.5%) | 2.0% |
| Original A + B | Regression | 29,300 | 976 (3.3%) | 15,188 (51.8%) | 1.6% |
| Revised pilot | Binary | 512 | 384 (75%) | 384 | 34.3% |
| Revised pilot | Multiclass | 512 | 384 (75%) | 384 | 35.5% |
| Revised pilot | Regression | 512 | 384 (75%) | 384 | 33.8% |
| Development | Binary | 29 | 20 (69.0%) | 20 | 26.2% |
| Development | Multiclass | 7 | 6 (85.7%) | 6 | 79.0% |
| Development | Regression | 12 | 7 (58.3%) | 7 | 7.4% |

See the aggregate receipts for [A](task-inputs-a.json),
[B](task-inputs-b.json), the [revised pilot](task-inputs-pilot.json)
and [real development](task-inputs-real.json). The revised pilot
describes verified inputs. The earlier [384-step training](typed-graph.md)
used the pilot before replacement. The 10,000-step runs on the original
source mix are unchanged.

## Three gaps to track

- **Class balance.** A minority class appeared in fewer than 20% of the
  support rows on 806 of 7,092 original binary windows (11.4%), 136
  of 512 revised pilot windows (26.6%) and 16 of 29 real datasets
  (55.2%). Combining that imbalance with typed categories gave 32 of
  7,092, 100 of 512 and 11 of 29 respectively.
- **Missing values.** Of 80,000 original windows, 376 contained missing
  data. None of those also had an explicitly categorical column. The
  revised pilot has no missing data. Eleven real datasets have missing
  cells. Six binary and one multiclass dataset combine missingness
  with categorical features.
- **Wide inputs.** Five binary, one multiclass and one regression
  development dataset exceed 64 columns. The original source mix
  includes wide examples. The new draw stops at 64. No binary window
  in the original runs had more than 32 observed levels in a typed
  category. This occurs in 58 of 512 revised pilot binary windows and
  seven of 29 binary development datasets.

The real panel is small and the support lengths differ. These counts
identify cases to test. They do not specify optimal sampling weights.
The [development breakdown](transfer-width.md) locates the existing gap
by width and missingness. The [indicator experiment](missing-flags.md)
tests whether explicitly exposing missing cells changes performance.

## What the counts mean

The [input audit](task_inputs.py) follows each physical training table
through the four actual row partitions. Effective task comes from the
labels in the support. A binary task can have more than two slots in a
legacy file's vocabulary. Each of the four views uses 768 labeled rows
and 256 queries. All four have the same schema and effective task, so
divide table and column totals by four to recover the number of source
tables and columns. Keep missingness, category counts in the context
and minority frequency at the window level. These can differ across
the four supports even for the same table.

An explicit categorical feature is identified by its feature type in the
input. The known set also includes [original graph categories](origins.md)
that were delivered to the model as numerical measurements. A categorical
table has at least one such feature. For the "above 32" check, count
distinct observed values among the labeled rows for each explicitly
typed category. For missingness, test every input cell, including the
query features. A categorical table can have missing values in its
numerical columns only.

The local development column uses a single evaluation episode per
dataset. Its support sizes vary. All 48 split IDs, input hashes, class
orders and query IDs have to agree with the frozen reference replay.
No query answer contributes to these counts. No local development
input enters the synthetic publication.

## Reproduce the counts

Use the [source reconstruction](origins.md), the [original schedules](replay-windows.md)
and the [verified synthetic pilots](graph-diversity.md). Run locally
with a fresh output destination for each check. The original arms must
reproduce every aggregate training count and the two independent
provenance totals. The new graphs must reproduce the per-task counts
from the actual model input audit.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
python "$doc/task_inputs.py" --root "$OUT" --tables "$TABLES" \
  --reference "$BASE/reference.json" --out "$OUT/task-inputs-real.json"
for letter in a b
do
  python "$doc/task_inputs.py" --root "$OUT" --pool "$S1" --letter "$letter" \
    --out "$OUT/task-inputs-$letter.json"
done
python "$doc/task_inputs.py" --root "$OUT" --pilot --out "$OUT/task-inputs-pilot.json"
```

After the [training draw](graph-training.md) has passed the packed-input
audit, use `--fresh` in place of `--pilot` with a separate output file.
