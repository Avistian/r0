# Do explicit missingness indicators help at inference?

The [task audit](task-inputs.md) found no training window with both an
explicitly categorical column and missing inputs, either in the long
control or the revised pilot. The [small missingness example](control-panels.md)
shows that a masked value can carry information. On a real dataset a
missing cell could be relevant, irrelevant or predictable from other
features. This study tests a specific possible remedy on the development
inputs. The published training data and existing scores stay fixed.

## Decisions before measuring the intervention

Use the original paper-size model at 10,000 steps under both seeds,
and the two corresponding models trained on the new graph draw if both
finish. Use the released weights through r0 as an additional diagnostic.
All predictions use one frozen transformer per task. No feature or
effect is selected using query labels. The 48 datasets, classes and
original query IDs must replay exactly. Keep the 37 complete datasets
unchanged.

Keep the original input columns. A feature qualifies for a flag if at
least one labeled row has a missing value and another labeled row has
an observed value. The selector only sees context inputs. For each
qualifying feature append one continuous column with 1 for a missing
value and 0 otherwise. Keep the original feature order and append the
flags in that order. Do not retrain the model.

To separate the extra width from the information in the indicators,
also run the same model with placebo flags. Shuffle only the added
columns jointly across rows, independently in the labeled and query
parts, with a NumPy generator seeded by `[36771, dataset position]`
starting at zero. This preserves the distribution and co-occurrence of
the flags within each part. Only this diagnostic permutation uses the
collection of query masks. On the aligned input each query uses its
own flags. The extra columns can affect column grouping and attention
even if the flags themselves have little predictive value.

A preflight count found 10 binary and one multiclass dataset with
missing inputs. They contain 10,368 queries. At least one feature
is missing for 4,450 queries. Across these datasets the context rule
adds 424 flags, eight for categorical columns. The largest resulting
width is 383. The 1,960 missing categorical query cells come from just
two datasets. The table with the most missing query cells contributes
137,797 of 158,042 cells, so use one vote per dataset.

Report the change from the original and the change from shuffled flags.
Keep both seeds together when resampling datasets within each task,
using 10,000 paired draws with seed 36772. Report results on the 10
binary datasets separately. A single multiclass dataset supplies no
information on variation across multiclass datasets. Show the effect on
the standard equal-task mean across all 48 development datasets too.
These checks are descriptive. No reporting split or benchmark ranking
uses these alternative inputs.

## What happened on the original control

The [replay](missing-study-base.json) measures aligned flags minus
each comparison. The first two columns give one vote to each of the
11 datasets. The final column weights all three task means equally
over the full panel, including the 37 untouched datasets.

| Model | Versus original, 11 | Versus shuffled flags, 11 | Versus original, all 48 |
|---|---:|---:|---:|
| Original, mean of two seeds | +.00311 | +.01039 | +.00063 |
| Released through r0 | +.00288 | +.00556 | +.00050 |

For the original control, the paired 95% intervals are
[−.01684, +.02739], [−.00254, +.03183] and
[−.00177, +.00371] respectively. On the ten binary datasets
the change from the original is −.00144 under A and +.00701
under B. The released model gains .00279 on those ten. We kept
the original inference inputs for the mixture comparison. These
results leave open whether training with missing data helps.
