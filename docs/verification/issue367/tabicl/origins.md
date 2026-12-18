# How many features started as categories?

**Many features started as categories, but very few had many levels.**
The [source and schedule audit](category-origins.json) recovered all 18,218
distinct input graphs underlying the 21,716 graph-derived S1 training
tables. Across the two short training schedules, 203,857 of 634,271
feature exposures (32.14%) came from a graph category or a declared
Equal-weight category. Only 11,227 (1.77%) were explicitly marked
categorical when the original learner received them.
See the [new graph experiment](typed-graph.md) for a separate draw
with explicit categorical nodes and binary targets at generation time.

| Delivered S1 source | Tables | Tables with a graph category | Originally categorical columns | All columns |
|---|---:|---:|---:|---:|
| Native | 5,718 | 3,909 | 66,694 | 168,382 |
| History | 7,997 | 5,423 | 121,395 | 307,001 |
| Nine-wide | 8,001 | 5,491 | 94,071 | 236,117 |

These are source counts. The following table counts training exposures
before and after [recoding](task-mix.md). Each seed contributes 10,000
tables. The long schedules count each table once, before the four row
windows. Some sources occur on both seeds.

| Training set | Explicit categories | Categories stored as numbers before recoding | Any known category before recoding | Tables with any known category |
|---|---:|---:|---:|---:|
| Short control A | 5,469 | 95,822 | 101,291 | 5,518 |
| Short control B | 5,758 | 96,808 | 102,566 | 5,442 |
| Long control A | 5,139 | 95,956 | 101,095 | 5,501 |
| Long control B | 5,529 | 96,526 | 102,055 | 5,428 |

In the long control, 203,150 of 634,247 feature exposures (32.03%) had
known categorical origins and 10,668 (1.68%) had explicit types.
The [four-window runs](window-results.md) keep their original inputs.

## What changed across the three source mixtures?

The [six audited schedules](category-origins-mixtures.json) use
20,000 physical table exposures per condition across the two seeds.
Each table contributes its columns once. The same source can occur on
both seeds. All selected columns have a resolved origin. Counts include
the last two source mixtures from the [screening plan](screen-plan.md).

| Schedule | Binary tasks | Explicitly categorical features | Known categories including numerical codes | Total features | Tables with any known category |
|---|---:|---:|---:|---:|---:|
| Four sources | 1,773 (8.87%) | 10,668 (1.68%) | 203,150 (32.03%) | 634,247 | 10,929 |
| 45% Native | 1,935 (9.68%) | 1,825 (0.29%) | 242,479 (37.89%) | 639,949 | 13,099 |
| History and Nine-wide | 2,032 (10.16%) | 0 | 278,249 (39.93%) | 696,772 | 13,669 |

Only Equal-weight declares categorical features in these training
files. Reducing its share from 25% to 5% and then zero increased the
number of graph categories but left only 729, 125 and zero tables
respectively with a declared categorical feature. Increasing the
fraction of graph categories does not by itself exercise the learner's
categorical vocabulary. The [new generator](typed-graph.md) declares
the types directly and draws genuine binary targets in fixed proportions.

## What did the recoding change?

On the short schedules the learner received 69,507 additional explicitly
categorical features. Of these, 57,304 (82.44%) were already graph
categories. A further 10,055 originated at numerical graph nodes and
2,148 were declared numerical in Equal-weight. The fraction of columns
with known categorical origins or categorical treatment therefore rose
from 32.14% to 34.06%. This distinction explains why a sevenfold rise
in explicit tags could have a [small effect on predictions](task-results.md).
The experiment changed representations without generating new mechanisms.

| Distinct nonmissing levels in the 768 context rows | Known categorical origin or type | Newly recoded numerical columns |
|---|---:|---:|
| Zero or one | 7,696 | 0 |
| Two | 118,518 | 3,108 |
| Three to nine | 77,629 | 5,906 |
| Ten to sixteen | 14 | 3,189 |
| More than sixteen | 0 | 0 |

This count concerns the short schedules. It excludes unmarked numerical
features, which can also have repeating values. No known category here
exercised the learner's 32-level cap. On the [development inputs](vocabulary.md),
34 of 524 categorical features exceeded that cap. These counts motivate
a separate test of genuinely higher-cardinality relationships. They do
not show that the cap caused the performance gap.

## Where the original types came from

For the three graph sources, the [preparation recipe](../../../../scripts/mixture367/pilot_recipe.py)
passed an empty list of categories when constructing the saved tables. A
graph feature can therefore originate at a categorical node, be rendered as
a standardized number, and reach training with a continuous type. Equal-weight
already records explicit feature types. For that source we count its declared
types, without inferring the origin of its numerical features.

[Replaying the generator](replay_origins.py) captures the actual split
between categorical and numerical nodes at the return of the upstream
graph sampler. Follow the permutation of the columns and removal of
constant features. Verify the values, source digest, saved payload hash,
episode identity and feature types for every retained training example.
The replay uses blocks 86–93 and never reads the protected query block.

[Replaying the transformations](graph_rewrites.py) separately checks
the 839 tables with quantization (296), changed tails (240), reduced
width (179) or masking (124). Verify the complete transformed table
identity and trace the surviving columns. Two features with identical
values can have different origins. For width reductions, use the actual
column selection order and check it against the delivered values.
For changes to individual values, check weak order and ties. Count the
origin at the source, even if a later transformation created new bins.

[The schedule audit](category_origins.py) joins the source types to
the saved physical table identities and to the exact columns recoded
during training. It stops on missing, conflicting or unresolved columns.
The level counts use only the 768 context rows per short-run table.
A generated category can be constant in that window. Later, the four
nonoverlapping windows of a table see different rows and the same columns.

### Why the Python hash seed matters

The upstream prior iterates over a set of variable groups. Its order
affects random draws. On 72 preparation records, covering 48 distinct
sources, [hash seed 0](hash-sensitivity-0.json) reproduced all 72 hashes.
[Hash seed 1](hash-sensitivity-1.json) reproduced none. The sample takes
the first three retained requests of width at most 32 by address for
each source and training block. The [original preparation instructions](../pools.md)
already specify `PYTHONHASHSEED=0`. The Python `-I` flag would silently
ignore that variable. We use `-s -P -B` instead, with no inherited module
search path. Preparation and training data are unchanged.

## Reproduce from local copies

Use the [local reference environment](released.md) for the graph replay.
The checked interpreter used CPython 3.12.3, CPU PyTorch 2.15.0 and
NumPy 2.5.5. Set `VCPU` to its Python executable and `SRC` to the
existing upstream source tree accepted by [the pinned reader](../../../../scripts/mixture366/upstream.py).
Use a private analysis directory `OUT` containing the [window checks](replay-windows.md)
and the existing short-run exports beside it. Set `S1` to the directory
of the four local training pools. Run from the r0 repository root.
Keep all per-table files local.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
for seed in 0 1
do
  env -u PYTHONPATH PYTHONHASHSEED="$seed" HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/hash_sensitivity.py" --upstream "$SRC" --pool "$S1" \
    --out "$OUT/hash-sensitivity-$seed.json"
  cmp "$doc/hash-sensitivity-$seed.json" "$OUT/hash-sensitivity-$seed.json"
done
env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
  "$doc/graph_rewrites.py" --upstream "$SRC" --pool "$S1" \
  --out "$OUT/graph-rewrites.jsonl"
for shard in 0 1 2 3
do
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/replay_origins.py" --upstream "$SRC" --pool "$S1" \
    --shard "$shard" --parts 4 --out "$OUT/source-$shard.jsonl"
done

export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
for letter in a b
do
  python "$doc/category_origins.py" --root "$OUT" --pool "$S1" \
    --cache "$letter" --out "$OUT/origin-inputs-$letter.jsonl"
done
python "$doc/category_origins.py" --root "$OUT" --pool "$S1" \
  --conditions 10000 --out "$OUT/category-origins.json"
cmp "$doc/category-origins.json" "$OUT/category-origins.json"
```

Once all three conditions have [window audits](replay-windows.md), reuse
the same cached origin records and run the wider comparison.

```bash
python "$doc/category_origins.py" --root "$OUT" --pool "$S1" \
  --conditions 10000 native45 history-nine --out "$OUT/category-origins-mixtures.json"
cmp "$doc/category-origins-mixtures.json" "$OUT/category-origins-mixtures.json"
```
