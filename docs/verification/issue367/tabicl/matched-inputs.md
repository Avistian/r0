# Preparing sources for matched mixture comparisons

Before measuring any corrected development run, repeat the
[coverage replay](coverage-replay.md). The [training distributions](walk-study.json)
and the [feature-only context check](walk-real.json) give different answers.
The first measures similarity to historical synthetic anchors. The second
measures whether the same radius includes a real context near a synthetic
neighbor. Neither observes how accurately a trained model predicts real
queries.

| Training inputs | Historical classification | Historical regression | Real context hits |
|---|---:|---:|---:|
| Original control, A | .837 | .826 | .600 |
| Original control, B | .843 | .841 | .596 |
| Native-heavy, A | .884 | .852 | .615 |
| Native-heavy, B | .869 | .852 | .621 |
| History and Nine-wide, A | .880 | .872 | .627 |
| History and Nine-wide, B | .874 | .859 | .613 |
| New typed graphs, both seeds | .644 | .684 | .648 |
| Reference Native | .876 | .881 | .634 |

These are mean fractions across 32 panels. For the real contexts use only
the input columns of the 48 development datasets. Six have fewer than
614 context rows. The [calculation](walkthrough_real.py) keeps these
six separate as well. A higher hit rate can coexist with a lower model
score. The [earlier paired training results](source-results.md) illustrate
why the final choice still needs actual training.

## Addressing the gaps

No graph in the 10,000-table new population has more than 64 inputs.
On the original four arms, the first pass through the width, vocabulary
and diversity checks leaves just 310 wide candidates before deduplication.
That gives few examples for learning how to select relevant features
among many columns.

* Keep the original [480 supplementary positions](coverage-supplement.md)
  and the additional 768 rare binary requests.
* Request another 512 [wide graph positions](coverage_width.py) for
  multiclass and regression. Use the same generator and filters. Within
  each block of 24 addresses, take offsets 19, 20, 22 and 23. Use blocks
  starting at 480, 504 and so on through 3,528. This yields 256 requests
  for each task and 32 requests at each class count from 3 to 10.
  Half of the requests include missingness. The
  [audit](matched_width.py) reconstructs the proposals, disjoint supports,
  observed feature types and masked values. A request can still fail.
* In the [candidate preparation](matched_bank.py), require 2–192
  active features, the full effective vocabulary in the labeled context,
  at least 1,536 distinct input rows there and at least 384 in every
  training support. Recheck constants, aliases and float32 diversity
  on the actual observations.
* Keep all original exclusions. For the four older arms, isolate the
  tables excluded solely at the constant-column check. In a separate
  [pass](matched_trim.py), remove columns with fewer than two distinct
  observed values among the labeled rows. A new level in a query row
  cannot rescue a column. Preserve every remaining value, tag, label
  and row identity. Measure the narrower input again and repeat the
  eligibility checks. Retain the original and new digests, the column
  indices and the reason for any second exclusion.
* In Native, History and Nine-wide use the [recovered type masks](origins.md)
  to restore categorical columns. Assert [exact preservation](matched_table.py)
  of observed values, targets, row identifiers and the source. Keep
  label values fixed when trimming unused declared outputs from the old
  sources. Build categorical dictionaries on support values first.
* For the new graphs, History and Nine-wide, prepare one more observation
  for up to 28% of the physical sources with no original missingness.
  The source hash chooses a fixed level and pattern for a table.
  Rates are .004, .025, .10 and .26. Use either independent missing cells
  or a rate based on the rank of one fully observed input. Fit the rank
  distribution on the 3,072 labeled rows. Recheck the masked context.
  If a variant fails, keep only the original. Never put both in a draw.
* Join the [support probes](contrast_probes.py) by the original digest
  and identity. The [selection data](matched_supply.py) retain only
  the first two probe results pooled across samples. Keep the third
  sample for a later stability check. Each changed observation gets new
  probe measurements. The original measurements can be reused after
  restoring types because observed numbers, missingness and targets
  are unchanged. The decision stump already uses the recovered types.

When History and Nine-wide offer the same underlying source, assign that
source to only one arm. Sort the two names, hash the immutable source
key with the fixed prefix `owner-367-v1` and take the parity of the first
32 bits. Fail on any other unexpected overlap. The held-back evaluation
blocks, private real examples and model predictions never enter this join.

### What the first checks caught

The [480 additional draws](supplement-audit.json) passed all four
window checks, covering 491,520 query targets. The draw contains
160 tasks of each kind, 360 tables with categorical predictors,
240 with missingness, 120 with 2–4 columns and 120 with 65–192.
Of 40 regression tasks selected for low but measurable predictive
signal, 25 were still in that band on a different sample, 9 were
easier and 6 had weaker signal. A single estimate of difficulty is noisy.

Of the 10,000 [original typed graphs](graph-training.md), the new
two-column minimum excluded one binary task at slot 1,728. It has
3,057 distinct labeled rows but only one active predictor. The
original training run retains it. The comparison bank keeps 9,999
originals and 2,789 optional masked variants. The other 29 mask
assignments left a constant column. A rejected mask does not remove
the original example.

Removing constant features recovered all 492 previously excluded
Equal-weight tables and all 92 Native tables in that category.
Of these recovered examples, 387 and 91 respectively still contain
varying categorical predictors. Dropping every table with any constant
feature would have distorted the candidate population.

## What remained before adding the supplementary draws

The three disjoint difficulty probes covered 34,947 source records.
Some records refer to the same underlying problem. The table gives
admission counts before resolving that overlap. “With types” counts
admitted tables with at least one declared categorical predictor.
“Trimmed” and “With types” can overlap.

| Bank | Checked | Admitted | Trimmed | Binary | With types | Optional masks |
|---|---:|---:|---:|---:|---:|---:|
| Native | 5,429 | 4,474 | 92 | 343 | 3,012 | 0 |
| History | 7,835 | 6,441 | 194 | 665 | 4,257 | 1,756 |
| Nine-wide | 7,783 | 6,482 | 144 | 555 | 4,345 | 1,716 |
| Equal-weight | 3,900 | 3,523 | 492 | 207 | 417 | 0 |
| New graphs | 10,000 | 9,999 | 0 | 3,333 | 7,500 | 2,789 |

Across the four older banks, 2,845 underlying problems appeared in
both History and Nine-wide. Deterministic ownership left 5,016 History,
5,062 Nine-wide, 4,474 Native and 3,523 Equal-weight problems. In total
there were 18,075 distinct admitted problems from these four sources.
Choosing an optional mask replaces an observation of the same problem.
It never increases the number of underlying problems.

An independent capacity check constructed every fixed substitution
on these four banks before adding the graph half. Each of the three
fixed draws used 201 binary, 1,598 regression and 188 multiclass tables
per class count with categorical predictors in its 5,000 older examples.
That gives 3,303 such tables per draw. For all nine combinations of
graph share and source ratio in the search, every class count had
sufficient supply. The tightest case left 53 unused Equal-weight tables
with nine classes. This checks supply and pairing. It does not measure
how much the final training populations resemble real data.

## What the wide supplement added

The [wide input audit](wide-audit.json) accepted 512 of 3,702 proposals,
filling every requested position. Missing classes in the labeled context
accounted for 807 rejections and the requested difficulty band excluded
953 proposals. These counts describe the particular rejection sampler.
Keep the failed proposals when estimating the cost of changing the mix.

All 512 survivors had more than 64 inputs and 92 exceeded 128. Exactly
256 were multiclass and 256 regression. There were 384 tables with
categorical columns, including 64 with only categorical columns. Of the
256 tables with missingness, 192 also had missing categorical values.
All 2,048 windows passed the packing checks, covering 524,288 queries.
Of 64 regression tasks selected for difficulty, 47 remained in the
requested band on a different sample, 10 became easier and 7 weaker.

The [publication check](matched_publish.py) measures the windows of each
chosen recipe again by task. In particular, count minority frequency in
each 768-row support, declared categories with more than 32 observed
levels and levels that appear only in queries. A whole table can have
one minority frequency while its four supports have four different
frequencies. Compare these counts with the [original inputs](task-inputs.md)
using training windows as denominators. Context lengths on development
data vary, so observed category counts can also vary with sample size.

## Reproduce the local preparation

Use a fresh output directory containing the earlier audits. Set `DOC` to
this document's directory, `OUT` to the local experiment root, `S1` to
the four synthetic pools and `UPSTREAM` to the checked local source.
Use the isolated reference environment only for generation. The
[generator instructions](coverage-supplement.md) define its setup.

```sh
for i in 0 1
do
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 \
    "$OUT/official/venv/bin/python" -s -P -B -u "$DOC/coverage_width.py" \
    --upstream "$UPSTREAM" --part "$i" --out "$OUT/supplement/wide-$i-1"
done

export PYTHONPATH="$PWD/scripts/mixture366:$PWD/scripts:$PWD/scripts/mixture367:$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in native history nine-wide equal-weight fresh
do
  python "$DOC/contrast_probes.py" --root "$OUT" --pool "$S1" \
    --arm "$arm" --out "$OUT/probes-$arm.jsonl"
done
for arm in native history nine-wide equal-weight fresh supplement rare
do
  python "$DOC/matched_bank.py" --root "$OUT" --pool "$S1" \
    --arm "$arm" --out "$OUT/bank/$arm"
done
python "$DOC/matched_width.py" --root "$OUT" --out "$OUT/bank/wide"
for arm in native history nine-wide equal-weight
do
  python "$DOC/matched_trim.py" --root "$OUT" --pool "$S1" --arm "$arm"
done
```

Read the [matched experiment plan](matched-plan.md) before comparing
training runs. Report the measured number of admitted examples in each
population alongside the requested counts.
