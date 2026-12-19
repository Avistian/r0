# How many different rows does a training table supply?

The [first 384 graphs](typed-graph.md) had 45,413 queries with a labeled
feature vector already present in the same window. For example,
regression slot 77 supplied only nine distinct feature vectors
among the 3,072 labeled rows. All 1,024 query targets could be read from
the matching labeled examples. This can happen when continuous features
are functions of a few discrete states. It also occurred in tables
requested with no categorical inputs.

There are two different risks. A table with just a few distinct rows can
teach a lookup strategy. A model can also see collisions from clipping
and category pooling. Only about 1% of the matches in this pilot arose
during preprocessing. Focus first on the diversity of the source rows.

## Follow-up decided before training on the larger draw

Use a separate training variant. Require at least half the labeled
feature vectors to be distinct, both across the 3,072-row support
(minimum 1,536) and within each of the four 768-row supports (minimum
384). Use the same support partition the learner will see. Class
stratification uses only context targets. Count exact whole vectors
in the original observed features, treating both signs of zero as equal.
Every retained column is observed. A category index identifies the same
string throughout a table.

This working threshold was chosen after examining the 384-table pilot.
It allows repeated examples, including small categorical vocabularies,
while excluding tables dominated by duplicates. In that pilot 48 of
384 supports fell below half. These tables accounted for 41,314 of
45,413 raw matches. The pilot informs the design. Its results cannot
independently confirm the effectiveness of the new rule.

Preserve each accepted graph that passes this test. For a failed
support continue with the next attempt in the same slot using the
original attempt limit. Keep the assigned target family, class count,
requested width and fraction of categorical features fixed. The
[proposal generator](typed_graph.py) also fixes the requested ceiling
of each column by slot. Which columns survive and how many distinct
values appear can change when a graph is replaced.
Preserve the previous selection and files separately. Record the
earlier rejection history, every new attempt and the new selection.
A missing slot prevents publication.

No query label or query match enters the diversity rule. Keep the
[separate development graphs](graph-holdout.md), common validation
panels, real development inputs and four-source control unchanged.
Report matches again on all selected tables before training. A lower
match rate alone cannot demonstrate better transfer.

## What changed in the pilot

The [revised draw](graph-extended-1.json) kept the original files at 336
addresses and replaced 48. The replacements needed 176 additional
proposals. Six of these proposals also had too few distinct rows.
The [independent row counts](row-matches-pilot.json) match the
[packed-input audit](graph-values-extended-1.json) on all four views.
Each draw has 393,216 query targets.

| Within a 768 + 256 window | Original | Revised |
|---|---:|---:|
| Raw queries with a labeled feature match | 45,413 (11.55%) | 5,436 (1.38%) |
| Matching context rows disagree on the answer | 10,849 | 1,437 |
| Exact unanimous answers on raw inputs | 33,947 (8.63%) | 3,802 (0.97%) |
| Matching queries after model preprocessing | 45,889 | 5,933 |
| Windows with matches for over half the queries | 186 of 1,536 | 4 of 1,536 |

Both draws include 128 binary, 128 multiclass and 128 regression
tables. Both have 288 tables with categorical features. In the revised
set 3,568 of 10,314 columns were categorical. Of these, 46 had more
than 32 observed levels and 14 had more than 128. Of the 512 binary
supports, 136 had minority frequency under 20% and 68 under 10%.
The [regression check](graph-limits-extended-1.json) found 25 queries
beyond ten standard deviations, up from 10. The largest magnitude
in the revised set was 71.83. All targets remained finite.

The [tree check](graph-signal-extended-1.json) used 2,304 support
rows for fitting and 768 other support rows for scoring. Permuting
categorical columns lowered skill by more than .01 on 194 of the 288
categorical tables, compared with 193 before replacement. The overall
tree skill fell from .4222 to .3993. Removing easy repetition still
left useful category information in many graphs.

The [test on encoded windows](graph-ext-packing.json) used the same
768 labeled rows and 256 queries per view as training. On the 288
categorical tables, shuffling the categorical features lowered tree
skill by .1971 using the model's ranked codes. The tree gained .00732
using the original integer codes and .00026 by keeping every level
instead of the most frequent 32. The [CPU comparison](graph-training.md)
tests whether the effect of integer codes carries over to the transformer.

## Check against the original training and development inputs

The four-source 10,000-step runs each used 40,000 windows with 256
queries apiece. Replaying the **original** inputs gives the counts below.
The low-diversity group fails the support rule above in at least one of
the five checks. A table counts once even when several windows fail.

| Original input | [Seed A](row-matches-a.json) | [Seed B](row-matches-b.json) |
|---|---:|---:|
| Queries | 10,240,000 | 10,240,000 |
| Raw queries with a labeled feature match | 1,352,225 (13.21%) | 1,418,810 (13.86%) |
| Exact unanimous answers on raw inputs | 707,479 | 775,958 |
| Tables in low-diversity group | 1,395 of 10,000 | 1,470 of 10,000 |
| Matches in that group | 1,241,554 (91.82%) | 1,308,497 (92.22%) |

This concentration points to a source of easy training examples. The
counts alone cannot tell us whether the transformer relied on them.
The [development replay](source-results.md) also scores saved predictions
on the queries that have no matching labeled feature vector.

One [local development check](row-matches-pilot.json) uses the actual
evaluation contexts. It found 1,726 matches in 40,837 queries.
Across the 48 datasets, the smallest fraction of distinct context rows
was 54.44%. The full contexts vary in size, so their rates are not
directly comparable with the fixed training windows. No development
data enters generation or training.

## Reproduce the replacement experiment

Keep the [original files](typed-graph.md) in place. Use the same
offline environment, pinned graph prior, seeds and Python hash seed.
The [driver](diverse_graph.py) reads the original acceptance log and
payload hashes, then writes a new directory. Its header records its own
hash and the original selection digest. The [independent check](audit_typed_graph.py)
groups full rows by their bytes after canonicalizing zero, verifies
the counts in each support and compares the complete earlier history
of each slot. A payload that passes has to keep its original hash.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
base="$OUT/graph-fresh"
next="$OUT/graph-extended-1"
env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
  "$doc/diverse_graph.py" --upstream "$SRC" --source "$base" --out "$next"
python "$doc/audit_typed_graph.py" --root "$next" --source "$base" --out "$next.json"
python "$doc/check_graph_values.py" --root "$next" --out "$OUT/graph-values-extended-1.json"
python "$doc/graph_limits.py" --root "$next" --values "$OUT/graph-values-extended-1.json" \
  --out "$OUT/graph-limits-extended-1.json"
python "$doc/graph_signal.py" --root "$next" --audit "$next.json" \
  --out "$OUT/graph-signal-extended-1.json"
python "$doc/graph_packing.py" --root "$next" --audit "$next.json" \
  --out "$OUT/graph-ext-packing.json"
python "$doc/row_matches.py" --root "$OUT" --tables "$TABLES" \
  --reference "$BASE/reference.json" --out "$OUT/row-matches-pilot.json"
for letter in a b
do
  python "$doc/row_matches.py" --root "$OUT" --letter "$letter" --pool "$S1" \
    --out "$OUT/row-matches-$letter.json"
done
```

The [larger draw](graph-training.md) runs this procedure independently
on each original batch. The publication records the digest of each
parent log and the number of replacements and extra proposals.
