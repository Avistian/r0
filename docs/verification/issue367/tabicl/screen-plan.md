# A fixed learner for comparing synthetic training sources

The [completed comparison](source-results.md) reports all six runs.

This is a development experiment for #367. It keeps the transformer, four
disjoint views per training table, task losses, batch size, learning-rate
schedule, preprocessing, update count and evaluation queries fixed. The
question is whether changing the source proportions moves transfer to
real development tables by more than the training and evaluation noise.

The [operator decision](../decision.md) uses a different, frozen scoring
procedure. This study cannot choose the official winner, authorize spend
or use the protected reporting split.

## When the learner is informative

The [control results](window-results.md) and [three checks](readiness-10000.json)
meet the following criteria on both seeds.

Before training the new source blends, check the unchanged four-source
baseline after 10,000 updates. Both seeds must beat linear and five-neighbor
prediction on 48 local development datasets. On 192 independent synthetic
tables they must do better with the true context labels than with a
permutation of those labels. Require each paired 95% interval to exclude
zero in the favorable direction. These are working criteria chosen for this
screen. The [2,500-step results](from-scratch.md) explain the controls.
No claim of parity with released TabICLv2 or Mitra follows from passing.

## Which mixtures to compare

Draw distinct physical tables for each seed and each condition. Keep
the original class and observation policy, including all categorical
features already in the selected tables. Never train on block 94 or 95.

| Condition | Native | History | Nine-wide | Equal-weight |
|---|---:|---:|---:|---:|
| Four-source control | 2,500 | 2,500 | 2,500 | 2,500 |
| More Native | 4,500 | 2,500 | 2,500 | 500 |
| History and Nine-wide | 0 | 5,000 | 5,000 | 0 |

- **More Native** exchanges 2,000 Equal-weight tables for 2,000 Native tables.
  An attempted 50% Native schedule exhausted an eligible replacement class.
  At 45%, both the original and new sources still contribute.
- **History and Nine-wide** tests the two sources with the largest fractions
  passing the [separate tree signal check](supply.json). Both use targeted
  changes to the upstream draw. This condition includes no typed categorical
  inputs because the three upstream adapters pass through numerical codes.
  The [source replay](origins.md) distinguishes graph categories from
  measurements even when both were delivered as numbers.

Each condition changes the distribution of tasks, feature counts and
categorical observations along with the sources. A change in model skill
would estimate the effect of this whole sampling choice. Use the
[separate input study](task-mix.md) to examine targeted changes on the
same underlying tables.

Two training seeds use the same source pools. Tables shared across
conditions help pair the comparison. They do not give independent draws
from a new generator population. The [planner](plan_mixtures.py) checks
the actual shares, source overlap, exact matching of evaluation entries,
10,240,000 training queries per run and the unchanged optimizer settings.
Report different numbers of task-specific updates if the mix changes them.

### Input audit before training

The [A](mixture-plans-a.json) and [B](mixture-plans-b.json) plans reproduce
the original schedule hashes exactly. Each cell below shows A then B.
Counts refer to source tables, before making four disjoint views.

| Condition | Binary | Regression | Pass tree check | More than 256 columns |
|---|---:|---:|---:|---:|
| Control | 903 / 870 | 3,680 / 3,645 | 9,041 / 9,100 | 39 / 45 |
| More Native | 970 / 965 | 3,557 / 3,521 | 9,334 / 9,349 | 39 / 45 |
| History and Nine-wide | 1,024 / 1,008 | 3,465 / 3,427 | 9,898 / 9,906 | 93 / 92 |

Within each seed, 8,000 and 5,000 of the control's 10,000 files appear
unchanged in More Native and History and Nine-wide respectively. The
tree check describes the selected inputs and does not filter this draw.
History and Nine-wide also uses wider tables. Equal query counts
therefore do not imply equal FLOPs or cost.

Recompute with the [source inventory](task-mix.md), local training
pool and the original control export or its interrupted checkpoint.
Use a fresh destination for each seed.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
doc=docs/verification/issue367/tabicl
for letter in a b
do
  run="outputs/issue367-tabicl/paper-v2-10000-$letter"
  if test -d "$run/interrupted"
  then
    run="$run/interrupted"
  fi
  python "$doc/plan_mixtures.py" --letter "$letter" --pool "$S1" \
    --control "$run" --inventory "$OUT/window-inventory.jsonl" \
    --supply "$OUT/supply.json" --out "$OUT/mixture-plans-$letter.json"
  cmp "$doc/mixture-plans-$letter.json" "$OUT/mixture-plans-$letter.json"
done
```

## What to report

Use the single final checkpoint from each run at step 10,000. Reuse
the same 48 local development datasets and within-task averages as the
[learning study](from-scratch.md). For each candidate, subtract control
skill on every paired dataset and seed, average the seeds within each
dataset, then average the three task means equally. Report both seeds,
binary, multiclass, regression, categorical and numeric slices and the
number of datasets with a gain for both seeds.

Use 10,000 bootstrap resamples of datasets within each task, preserving
the pairs. Report 95% intervals plus 97.5% intervals at the final step
for the two comparisons with the control. The wider intervals apply a
Bonferroni correction for these two contrasts. They cannot correct
repeated reuse of the development panel or capture new-seed variation.
A direction is promising if both seed gains and the wider lower bound
are positive. Report task regressions separately even when the average
improves. Show the same contrasts at 2,500, 5,000 and 7,500 as descriptions
of the learning path. Do not select the best checkpoint retrospectively.

Repeat any promising effect on fresh synthetic sources and a second model
scale before freezing a stream for architecture work. Keep synthetic
validation, independent mechanisms, development transfer and protected
confirmation separate.
