# What reaches the transformer during mixture development?

The four original S1 pools are immutable. These are the short
2,500-step experiments. Two seeded 10,000-table
training schedules use 2,500 tables per source. Source identity, row
membership, validation labels and reserved tables stay fixed within each
seed when testing the two training changes. Seeds 36701 and 36702 change
initialization and sampling order. Both use S1. Some sources occur in
both schedules, so pooled counts describe exposures.

| Training input | Original A | Both changes A | Original B | Both changes B |
|---|---:|---:|---:|---:|
| Binary tasks | 903 | 3,310 | 870 | 3,292 |
| Multiclass tasks | 5,417 | 3,010 | 5,485 | 3,063 |
| Regression tasks | 3,680 | 3,680 | 3,645 | 3,645 |
| Tables with a typed categorical feature | 381 | 4,596 | 370 | 4,577 |
| Explicitly typed categorical features | 5,469 | 39,384 | 5,758 | 41,350 |
| All features | 314,047 | 314,047 | 320,224 | 320,224 |

[Seed A audit](treatments-a.json) · [Seed B audit](treatments-b.json) ·
[Real input inventory](dev-inputs.json) · [Original pool audit](observations.md) ·
[What the models learned](task-results.md)

## Two separate changes

- **Binary tasks.** A seeded coin selects 45% of multiclass slots in
  expectation. With at least three observed classes, choose a random
  partition into two nonempty groups using the support labels. Assign
  any remaining declared classes a side without inspecting query outcomes.
  Keep the original problem if the grouping would introduce a direct
  target copy or a bijection on support. Apply the same mapping to the
  training targets. This makes binary problems from existing relationships.
- **Categorical inputs.** On a seeded two-thirds of slots, look for
  numerical features with 2–16 distinct observed support values and
  enough repeated observations. Select a subset and preserve each
  observed level as a distinct token. New values share an unseen token.
  This removes order and can be harmful when the values are genuinely
  ordered. The policy has no access to the original graph's column types.
  The treatment adds no new causal dependencies or high-cardinality lookups.

The four conditions are original, binary only, categorical only and both.
[The row audit](check_treatments.py) decodes the changed columns and
compares labels and every unaffected column. It also checks that the two
changes compose exactly. The share of features explicitly marked
categorical rises from 1.77% to 12.73%. Many of the recoded columns were
[already generated as categories](origins.md) and stored as numbers.
The 48 development datasets have 524 categorical columns out of
1,578 (33.21%). These are descriptive statistics. Matching
the development distribution is not an optimization target.

The [class-balance audit](imbalance.json) counts minority labels on
support alone. Across both schedules, the minority share falls below
20% on 193 of 1,773 original binary tasks (10.9%) and 1,735 of 6,602
after the change (26.3%). That occurs on 16 of 29 real binary development
datasets (55.2%). Both seeds have a median training minority share near
38% originally and 30% after the change. The development median is 18.8%.
These statistics distinguish adding two-class problems from adding
examples with rare outcomes.

## Inspect a changed training example

The [two examples](samples.json) show the first slot in each combined
schedule where both changes apply and a converted column has at least
three observed values. They include original class counts, the new class
assignment, and each original feature value with its categorical token.
Counts cover only the 768 context rows.

- A, slot 19, Nine-wide. Six classes become groups of 429 and 339 rows.
  Three input columns change type. Column 6 has five distinct levels.
- B, slot 14, History. Four classes become groups of 582 and 186 rows.
  Five input columns change type. Column 5 has five distinct levels.

The [sample reader](sample_changes.py) also checks the assignment on
the 256 training queries and that all other feature values stayed fixed.

## What changes numerically?

The v2 path standardizes categorical codes ranked on context.
[Inspect the actual model inputs](check_representation.py) after packing
and normalization. A sign reversal is the largest possible change for
many two-level features. Compare against both the original and its
negative with absolute and relative tolerances of 0.00001.
Classify each table by the largest change to any converted context column.

| Largest change on a converted table | [A](representation-a.json) | [B](representation-b.json) |
|---|---:|---:|
| Same values | 327 | 335 |
| Sign reversal | 1,196 | 1,175 |
| Other change | 2,692 | 2,697 |

Across both seeds, 5,389 of the 8,422 recoded tables have changes beyond
sign. The encoder can still conflate rare or unseen levels. Counts of
categorical metadata alone overstate the change to the input.

## Shortcuts and the next scale

The original v4 schedule screens all 3,072 labeled source rows. On the
768 rows actually used for training, six tables in A and five in B have
an exact target copy, a bijective categorical relabeling or an affine
reconstruction within tolerance. These are easy synthetic examples.
They contain no evidence that a held-out query label reached the model.
The paired training comparisons retain the same original draw for all
four policies. Do not describe that draw as free of shortcuts.

The optional `--support-screen exact-v1` checks every configured support
size, including the first representative of each observed class.
The [independent replay](check_exact_support.py) of all 20,000 slots
finds zero remaining violations of those checks on the two revised
schedules. Validation and reserved membership are identical. In addition
to replacing the six and five shortcuts, using a different spare changes
79 and 39 later replacement slots. The 85 [A](exact-a.json) and 44
[B](exact-b.json) changes preserve source arm, task type and class count.

For longer training, `windows-v1` gives each source four disjoint views
of 768 support and 256 query rows. It stratifies support by observed
class, rejects classes with fewer than four examples and screens every
window. Each source row has one use in its original role. This increases
row exposure without creating more independent source tables.

## How many independent tables can we draw?

The [source inventory](supply.json) covers training blocks 86–93.
It counts the physical table behind each entry. Some entries in
History and Nine-wide refer to the same table.

| Source | Available | Pass all four windows | Also pass the tree signal screen |
|---|---:|---:|---:|
| Native | 5,718 | 5,429 | 4,848 |
| History | 7,997 | 7,835 | 7,689 |
| Nine-wide | 8,001 | 7,783 | 7,769 |
| Equal-weight | 3,987 | 3,900 | 2,921 |
| Distinct across sources | 22,205 | 21,562 | 19,907 |

The last column reports a separate out-of-bag ExtraTrees check.
It is a diagnostic. The four-window runs use the middle column of
screened tables. A balanced 10,000-table run needs 2,500 per source,
leaving 1,400 from Equal-weight. A second nonoverlapping draw of that
size and composition requires fresh generation. A single-source run
of 10,000 distinct tables is infeasible for every source here.
Reusing tables across matched conditions can control random variation.
Reusing the same table within a run would change the experiment.

## Can we get more binary tasks without regrouping?

Across all four sources, [the binary inventory](binary-supply.json) finds
2,187 eligible two-class tables from 2,002 distinct physical sources.
This sets an upper bound of **20.02%** binary in one 10,000-table run
without changing labels or repeating a source. Holding source proportions
fixed can lower it further. Reaching the short experiment's 3,310 and
3,292 binary tasks this way would require at least 1,308 and 1,290 fresh
eligible sources respectively.

| Source | Eligible binary tables | With a known categorical feature | Minority below 20% in all four contexts |
|---|---:|---:|---:|
| Native | 434 | 297 | 105 |
| History | 862 | 589 | 52 |
| Nine-wide | 668 | 436 | 72 |
| Equal-weight | 223 | 50 | 14 |
| Distinct across sources | 2,002 | 1,241 | 228 |

For the distinct row, a source qualifies when at least one of its
delivered versions qualifies. Only 83 sources fall below 10% minority
share in all four contexts. There are 1,866 distinct binary sources if
we also require the separate ExtraTrees check.

The [counter](binary_supply.py) uses the learner's effective vocabulary.
All 1,964 binary graph entries declare space for ten labels in the file
and show exactly two labels in context. The 223 Equal-weight entries
declare two labels. Both classes appear in every context window.
The inventory counts only training blocks 86–93 and never uses query
labels to choose the task or the class balance.

## How much weight do binary tasks get?

The [source comparison](screen-plan.md) uses 40,000 views per seed
and two separate predictors. The classifier averages its loss over the
classification views in each four-table batch. With a binary table and
three regression tables, the binary table supplies the entire classifier
loss. With a binary table and three multiclass tables, it supplies a
quarter. Averaging this fraction over classifier updates gives the last
column below. It describes the coefficients in the objective before
gradient clipping and the optimizer. Individual gradients vary in size.

The [replay](batch_balance.py) calls the original batch routing function
and checks each divisor. It obtains effective tasks from the pinned
context inventory, then checks the totals against the actual loaded
views. [Both seeds](batch-balance.json) are shown in A / B order.

| Source mix | Views marked binary on disk | Effective binary views | Classifier updates | Updates including binary | Binary loss weight |
|---|---:|---:|---:|---:|---:|
| Original | 560 / 544 | 3,612 / 3,480 | 9,816 / 9,812 | 3,132 / 3,027 | 14.32% / 13.75% |
| 45% Native | 96 / 128 | 3,880 / 3,860 | 9,837 / 9,849 | 3,320 / 3,338 | 15.06% / 14.91% |
| History and Nine-wide | 0 / 0 | 4,096 / 4,032 | 9,863 / 9,862 | 3,507 / 3,476 | 15.66% / 15.41% |

The archived task field alone misses most binary examples. Changing
source proportions supplies little additional binary weight. The
[new graph draw](graph-training.md) requests two classes directly
on 3,334 of 10,000 tables. The binary fraction among classification
tables is therefore about half in that separate draw.

After [replaying the training windows](replay-windows.md) and creating
`window-inventory.jsonl`, use the shared analysis directory containing
the input reports. Its parent holds the matching training runs.

```bash
python "$doc/batch_balance.py" --root "$OUT" --out "$OUT/batch-balance.json"
```

## Reproduce the input counts

Use an existing local S1 pool and downloaded synthetic run evidence.
Run from the repository root with the project environment active.
The command uses the first attempt's immutable schedule when available.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
doc=docs/verification/issue367/tabicl
root=outputs/issue367-tabicl
out=$(mktemp -d "$root/replay.XXXXXXXX")
for letter in a b
do
  run="$root/paper-v2-2500-$letter"
  if test -d "$run/interrupted"
  then
    run="$run/interrupted"
  fi
  python "$doc/check_treatments.py" --pool "$S1" --run "$run" \
    --letter "$letter" --out "$out/treatments-$letter.json"
  python "$doc/check_representation.py" --pool "$S1" --schedule "$run/schedule.json" \
    --counts "$out/treatments-$letter.json" --out "$out/representation-$letter.json"
  python "$doc/check_exact_support.py" --pool "$S1" --root "$out" \
    --letter "$letter" --out "$out/exact-$letter.json"
done
python "$doc/check_imbalance.py" --root "$out" --tables "$TABLES" --pool "$S1" \
  --out "$out/imbalance.json"
python "$doc/sample_changes.py" --root "$out" --pool "$S1" --out "$out/samples.json"
```

For the supply audit, set `FILTERS` to the four per-source training
logs from [check_filter.py](check_filter.py). The reader checks the
publication, inventory, filter code, library version, record order and
decision threshold before combining them with the window checks.

```bash
python "$doc/check_supply.py" --pool "$S1" --filters "$FILTERS" \
  --inventory "$out/window-inventory.jsonl" --out "$out/supply.json"
```

After the [origin replay](origins.md), use the same local `OUT` for the
source masks, counts and verified `window-inventory.jsonl`.

```bash
python "$doc/binary_supply.py" --pool "$S1" --root "$OUT" --out "$OUT/binary-supply.json"
cmp "$doc/binary-supply.json" "$OUT/binary-supply.json"
```
