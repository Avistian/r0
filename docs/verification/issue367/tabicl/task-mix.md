# What reaches the transformer during mixture development?

The four original S1 pools are immutable. Two independent 10,000-table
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
| Tables with a categorical feature | 381 | 4,596 | 370 | 4,577 |
| Categorical features | 5,469 | 39,384 | 5,758 | 41,350 |
| All features | 314,047 | 314,047 | 320,224 | 320,224 |

[Seed A audit](treatments-a.json) · [Seed B audit](treatments-b.json) ·
[Real input inventory](dev-inputs.json) · [Original pool audit](observations.md)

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
  ordered. The original intent of each low-cardinality column is unknown.
  The treatment adds no new causal dependencies or high-cardinality lookups.

The four conditions are original, binary only, categorical only and both.
[The row audit](check_treatments.py) decodes the changed columns and
compares labels and every unaffected column. It also checks that the two
changes compose exactly. The new views raise categorical feature exposure
from 1.77% to 12.73%. The 48 development datasets have 524 categorical
columns out of 1,578 (33.21%). These are descriptive statistics. Matching
the development distribution is not an optimization target.

The [class-balance audit](imbalance.json) counts minority labels on
support alone. Across both schedules, the minority share falls below
20% on 193 of 1,773 original binary tasks (10.9%) and 1,735 of 6,602
after the change (26.3%). That occurs on 16 of 29 real binary development
datasets (55.2%). Both seeds have a median training minority share near
38% originally and 30% after the change. The development median is 18.8%.
These statistics distinguish adding two-class problems from adding
examples with rare outcomes.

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
```
