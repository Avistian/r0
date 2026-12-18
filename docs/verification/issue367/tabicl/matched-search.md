# Which other recipe should we train?

The [three fixed comparisons](matched-plan.md) isolate specific source
substitutions. This search deliberately explores several changes together.
Its single output is a fourth blend to train alongside those three.
No model result from a corrected population is used to design the search.

## Fix the amount of supervision

In all conditions use the [same transformer schedule](../../../../scripts/mixture367/typed_schedule.py).
Every schedule contains 10,000 distinct tables and four disjoint views
of each table. Each view has 768 labeled rows and 256 queries.
Preserve the task, class count, output permutation, view number and
position in the schedule for both seeds. The trainable model receives
a total of 10,240,000 query targets in each run.

Within each class count, the [design](matched_design.py) keeps a new
graph in its original slot when it is reused. Place the other tables
with one deterministic permutation of the free slots. The seed sequence
contains 36780 and the target class count, using zero for regression.

For the three fixed draws, give each multi-class role as equal a share
as possible of every class count from 3 to 10. Assign remainders in
rotation. Fill any residual capacity with the shared graph group.
Match on the presence of declared categorical features. Use exact
minimum-cost assignments without replacement for the changed sources.
The distance is the sum of absolute differences in the following terms.

* Base-two logarithm of width
* Four times the declared categorical fraction
* Five times the boosted-tree loss reduction, clipped to [−.5, 1]
* Eight times the minority share for binary problems
* Eight times the measured missing fraction

Add the partner's selection cost. A poor pairing cannot be rescued
by reusing the same table twice. Exact matching on task and category
presence leaves possible differences in difficulty, vocabulary size
per feature and width. Measure the residual differences.

## Explore 72 further recipes

Start from the [same verified synthetic supply](matched-inputs.md).
Each row below represents an independent setting in the search.
Levels selected together in one row are deliberately coupled.

| Factor | Choices |
|---|---|
| New graph share, including supplementary draws | 35%, 50%, 65% |
| Remaining source shares in order History, Nine-wide, Native, Equal-weight | 30/30/30/10, 36/36/8/20, 22/22/22/34 |
| Breadth | Standard, or favor widths 2–4 and 65–192 more strongly |
| Difficulty | Moderate or favor difficult examples with reproducible signal |
| Additional mask assignment | 6% or 28% of eligible sources before selection |

Reserve 2,950 binary examples in the new graph group. The standard
setting selects 1,360 with at most 612 minority labels in 3,072.
Broad uses 1,680. Divide the remaining new graphs equally between
multiclass and regression. Allocate multiclass counts in proportion to
available schedule slots. For each value of K distribute the other
sources by largest remainder. The [training guard](../../../../scripts/mixture367/blend_schedule.py)
checks those quotas again. The fixed blends use 1,590 imbalanced
binary examples in the shared group and the broad, moderate policy.
Use 18% mask assignment in their shared roles. Across substitutions
preserve the original observations after restoring column types.

### Selection cost within each eligible group

Minimize a fixed sum. Add a uniform value in [0, 1) from the physical
source hash to preserve variation. Add 6 for a binary task solved by a
one-split rule on both checks or a regression task with only two response
levels. Add 2 for fewer than 32 minority observations. Add .8 if either
boosted-tree reduction lies outside [.02, .98] and .7 if the pooled
reduction lies outside the interval. Use −.5 for an undefined reduction.
Add .35 times the distance to the target, .50 for moderate or .25 for
difficult. In the difficult setting, subtract .90 for two reductions
in [.02, .15) and .35 for a pooled value in [.02, .25).

Subtract .20 for edge widths, or 1.30 with broad coverage, .55 for
supplementary examples, and .15 for categorical data. These are design
choices. Check the distributions that actually result and the stability
of the difficulty measurements separately. The [three-way probes](contrast_probes.py)
pool only the first two samples when selecting examples.

## Score only synthetic data

Use 32 historical pairs of synthetic reference panels from blocks 32–47
for discovery. Verify digests and disjointness against the 32 historical
pairs in blocks 48–63 used for the later [coverage check](coverage-replay.md).
Each group has 76,800 different table hashes. Both groups predate this
study. Reserve the later group for comparing frozen draws. These are
historical diagnostics, with no claim of fresh test performance.

Within each reference, match the smaller accepted sample count of
the anchor and baseline separately for classification and regression.
Take that many anchors using seed 366. Standardize by the anchor
standard deviations with the original minimum scales. For every
anchor use the distance to its third other anchor as an inclusive
radius. Measure hits in the eight feature statistics, four clipped
model scores, and the twelve quantities together.

If `h` among `N` candidate tasks fall within one radius, a uniform
sample of `n` tasks without replacement hits this neighborhood with
probability `1 − C(N − h, n) / C(N, n)`. For example, with three hits
among eight tasks and a draw of three, the probability is
`1 − 10/56 = 46/56`. Use the exact expectation to remove sampling
noise between recipes. The [implementation](matched_coverage.py) uses
the same inclusive distance comparison as the historical calculation.
A rounded square root can move an exactly equidistant point across
the boundary if the radius is squared again.

### Minimum conditions and ranking

Require at least 5,000 tables with categorical predictors, 800 with
missing values, 150 narrow, 200 wide and 1,334 imbalanced binary tasks.
Permit at most 166 binary tasks with a consistently successful one-split
rule and at most 33 two-level regressions. Require at least 1,667
examples per task in the useful band on both checks. Require at least
1,000 physical replacements against each named corrected alternative.

Use the lower of classification and regression for each coverage
quantity. Average over panels except when measuring the tenth percentile.
Compute the following weighted score.

| Component | Weight |
|---|---:|
| Mean shape coverage | .35 |
| Mean similarity in model behavior | .20 |
| Mean joint coverage | .20 |
| Tenth percentile of shape coverage across panels | .10 |
| Breadth | .15 |

For breadth, divide the counts of typed, missing, narrow, wide and
imbalanced binary tasks by 6,500, 1,800, 450, 800 and 1,667. Add one
further ratio for the least frequent hard-task count divided by 250.
Cap each ratio at one and take the mean of the six ratios. Pick the
highest eligible score, with ties broken by recipe identifier. Stop
and record an unsuccessful search if every candidate fails. This
synthetic score decides which challenger to train. Use the [separate
development rule](matched-plan.md) to choose a model for further work.

## Freeze the inputs

After [preparing the sources](matched-inputs.md), set `SOURCE366` to
the historical bank directory containing `bank32` through `bank63`.
Run the [offline selection](matched_freeze.py) in a new directory.

```sh
python "$DOC/matched_freeze.py" --root "$OUT" --pool "$S1" \
  --bank "$SOURCE366" --out "$OUT/frozen"
sha256sum "$OUT/frozen/sealed.json"
```

Keep the digest with the experiment. The seal names the input ledgers,
code, validation sets, schedule signatures and selected indexes. Retain
`grid.jsonl` with all scores, settings, counts and exclusion reasons.
Verify these files and the selected table bytes before any training
submission. Store private prediction records separately.

The [catalog reader](matched_catalog.py) independently recomputes all
eligibility checks and the five contributions from the saved measurements.
It checks each distinct index and preserves the exact ledger bytes in
nine files of eight lines. Concatenating these files in the order returned
by `parts()` must reproduce the digest in the seal.

```sh
python "$DOC/matched_catalog.py" --source "$OUT/frozen" --seal "$SEAL" \
  --out "$OUT/recipe-catalog"
```

After selecting the challenger, inspect how much the weights matter.
Drop one component at a time, keeping the relative weights of the others
and all exclusions. Also compare equal weights. These are diagnostics.
The original five weights and the selected index remain fixed.
