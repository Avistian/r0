# How many different rows does a training table supply?

The [first 384 graphs](typed-graph.md) had 45,413 queries with a labeled
feature vector already present in the same window. In the most extreme
case, regression slot 77 supplied only nine distinct feature vectors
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
requested width and fraction of categorical features fixed. Individual
category ceilings can change across attempts as in the original draw.
Preserve the previous selection and files separately. Record the
earlier rejection history, every new attempt and the new selection.
A missing slot prevents publication.

No query label or query match enters the diversity rule. Keep the
[separate development graphs](graph-holdout.md), common validation
panels, real development inputs and four-source control unchanged.
Report matches again on all selected tables before training. A lower
match rate alone cannot demonstrate better transfer.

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
```

The [larger draw](graph-training.md) runs this procedure independently
on each original batch. The publication records the digest of each
parent log and the number of replacements and extra proposals.
