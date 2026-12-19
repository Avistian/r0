# How to choose a development mixture with the corrected inputs

This is a fixed-model comparison for #367. The [first six runs](source-results.md)
changed the task distribution, category encoding and number of updates
to each predictor when a source weight changed. This experiment makes
the alternatives match on task, vocabulary size and optimizer exposure.
The [original operator decision](../decision.md) has its own requirements.
Keep this choice provisional for architecture work.

## Which inputs to compare

Keep the original equal-weight four-source control and train on the new
[balanced graphs](graph-training.md). Compare both with these three
matched blends. Numbers are **distinct physical tables per condition**.

| Condition | Common graphs | Native | History | Nine-wide | Equal-weight |
|---|---:|---:|---:|---:|---:|
| Matched equal | 5,000 | 1,250 | 1,250 | 1,250 | 1,250 |
| Matched Native-heavy | 5,000 | 2,250 | 1,250 | 1,250 | 250 |
| Matched History and Nine-wide | 5,000 | 0 | 2,500 | 2,500 | 0 |

Add a sixth condition chosen by a separate [synthetic-only search](matched-search.md).
Vary the graph share, breadth, missingness and task difficulty beyond
the three fixed substitutions. Select a single challenger before
reading any corrected development scores. Record every recipe and
its acceptance or rejection. Hold the model, task and class counts,
output permutation, training budget and validation inputs fixed. With
several factors changing, any gain measures the complete recipe.
Budget this challenger together with both seeds of the fixed runs.
If the reservation ceiling precludes a complete pair, report the
missing comparison instead of ranking a partial run.

In each matched blend, the shared graph half has 3,034 binary, 983
multiclass and 983 regression tasks. The four older source populations
cannot supply 3,334 different binary problems in every condition.
Common graphs include new [width, missingness and imbalance draws](coverage-supplement.md).
Use S1 blocks 86–93 for the other half. Assign every column with a
[recovered categorical origin](origins.md) its categorical type.
Keep the original labels and the declared classes seen in the context.
No binary threshold is fitted to any numerical response.

### Exact changes within the matched comparison

In the [schedule](../../../../scripts/mixture367/blend_schedule.py), the
three letters of a role name give the sources in the order of the table
above. H means History, T means Nine-wide, N means Native and E means
Equal-weight. Repeated letters refer to the same physical example.

| Role | Binary | Multiclass | Regression | Effect |
|---|---:|---:|---:|---|
| HHH | 75 | 588 | 587 | Shared |
| TTT | 75 | 587 | 588 | Shared |
| NNH | 75 | 588 | 587 | Native changes to History only in the last condition |
| ENT | 60 | 470 | 470 | Three distinct sources |
| EET | 15 | 117 | 118 | Only the last condition drops Equal-weight here |

This changes exactly 1,000 tables between matched equal and Native-heavy.
It changes 2,500 between matched equal and History plus Nine-wide.
Each blend has 3,334 binary, 3,333 multiclass and 3,333 regression tasks.
Reuse the full graph schedule's class count, output permutation, task
and table position at every update. All corrected populations
have the same four passes over 10,000 tables, with a different example
order in each pass. Two model seeds use the same physical population
in each condition. This measures sensitivity to training order and
initialization. It does not sample a new population for the second seed.

## Selection before training

Use synthetic data alone to check coverage. Include the
[historical reference panels](coverage-replay.md), support-only probe
difficulty, presence of nominal variables and actual width and missingness.
Use only the 3,072 labeled rows for eligibility. Reserve output labels
on the other 1,024 rows for integrity checks and training. Reject duplicate
sources, low input diversity, incompatible class counts and target
aliases. The [contrast probes](contrast_probes.py) use three disjoint
samples of 1,024 labeled rows. Within each sample fit on 614 and score
410. Use the first two samples for comparing difficulty. Report the
third separately as a stability check. These samples come from the same
source, which was screened using the full context.

Classification difficulty uses reduction in Brier loss against a
constant probability distribution. Measure regression by reduction in
squared error. Pool the losses within a table before forming the ratio.
The [historical coverage replay](walkthrough_inputs.py) retains its
original classification error measure. A one-split classifier that
reaches .80 symmetric skill in both samples flags an unusually simple
binary problem. Report how many remain after choosing the population.

Do not use the development examples, the official predictor, query
scores or a transformer checkpoint to select synthetic tasks.
Describe the final coverage and publish the three exact training
indexes' digests before running these arms.

## Reading the result

Use the same 56M-parameter transformer, training code, two seeds,
optimizer, batch of four tables, and one predictor for each task.
Compare only step 10,000 for the decision. Earlier steps describe
learning. Reuse the fixed 48 local development datasets and the
[original score](window-results.md). Score classification by Brier
loss and regression by RMSE. Compute symmetric skill against the
constant separately on each dataset. Average over seeds within each
dataset, then average the three task means equally. Do not average
predictions. Report the gap to the single-view released TabICLv2 run.

Rank the complete conditions by that score. Report the highest score and
the carry-forward recipe separately if they disagree. For the latter,
exclude conditions that lose more than .02 on any of the three tasks
relative to the original control. Rank the remainder by mean score
and break exact ties by the weaker seed, then the original control.
Report changes on imbalanced, categorical, wide and missing-data
subsets. These can be small or overlapping.

Compare each pair on the same examples. For 10,000 bootstrap replicates,
resample datasets within each task, preserving each pair of seeds.
Show 95% intervals and simultaneous Bonferroni intervals at
1 − .05/15 for the fifteen pairwise differences. Keep the denominator
even if a run is incomplete.
Call the top choice a **clear winner** only if it meets the task guard,
beats every alternative on both seeds and has a positive lower bound
in every wider comparison. Otherwise report an empirical lead or tie
and the exact recommended recipe. The intervals cover dataset resampling.
They cannot correct reuse of the development panel or establish
performance on fresh training populations.

### Check sensitivity to individual datasets

The [ranking code](matched_rank.py) reruns the empirical and guarded
choice after removing each dataset in turn. It also recomputes both
choices on the same 10,000 paired, task-stratified bootstrap samples
used for the intervals. Every repeat keeps both seeds together and
checks the three task losses against its resampled control. Counts of
how often a mixture leads describe sensitivity to panel composition.
They cannot measure the probability of winning on future data. Record
the mean over 48 equally weighted datasets to illustrate the effect of
giving binary tasks more weight. The primary ranking still uses equal
weights on the three task means.

### Explain changes in predictive behavior

The [task diagnostics](matched_metrics.py) operate on verified predictions
at 10,000 updates. Recompute the area under the ROC curve, balanced
accuracy, Brier error and top-label calibration error for binary tasks.
Identify the 16 datasets whose less frequent class accounts for under
20% of labeled rows. On each one measure recall for that class and for
the other class separately. Pick the most probable class with a fixed
class order. The query frequencies never define the minority class.
Keep the original probabilities and thresholds.

Report accuracy, Brier error and log loss for multiclass predictions.
For regression divide RMSE and average 90% interval width by the
within-query standard deviation of each dataset. Also report R² and
observed interval coverage. The scale uses the population convention,
with denominator equal to the number of query rows. These statistics
are for evaluation only.

Calculate each metric per dataset and seed first, then average the two
seeds and finally the datasets within a group. For prespecified metrics
compare each recipe with the control and released reference. Report
candidate minus comparator in the metric's natural units. The diagnostic
95% intervals resample paired datasets within a group 10,000 times and
are unadjusted for multiplicity. These measurements do not affect the
choice of recipe or the definition of a clear winner.

The separate small CPU runs compare the old control, new graph draw and
the same graphs with categories exposed as numeric codes. Check the
effect on independent synthetic graphs and repeat promising differences
on fresh sources before using them to fix the final production prior.
Keep the protected reporting panel out of all these comparisons.
