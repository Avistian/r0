# Could the earlier shared transformer choose a training mixture?

**The early 1.93M-parameter model was too weak to choose a mixture.**
The [later 10,000-step pair](window-results.md) passed separate checks
for an exploratory comparison. The earlier learner uses context and fits
full-row training on an A100. Heavy categorical augmentation reduced
transfer on both seeds. The [balanced evaluation](evaluation-mix.md)
shows where the model fails even when the answer is present in context.
The [later single-view comparison](released.md) measures the gap to the
released TabICLv2 on the same local development split. Mitra remains unmeasured.

[Context experiment](context-study.md) · [Local reproduction](replay.md) ·
[Input audit](quality.json) · [Paired inputs](paired-inputs.json) ·
[GPU evidence](capacity.json)

## What is actually in the training pool?

The [inventory check](check_inputs.py) and [value checks](input_quality.py)
cover every selected training table in S1 blocks 86–93. All 25,703
payloads match their hashes. Reconstructing the numerical codes, features
and targets also reproduces the source digest for all 5,718 Native and
3,987 Equal-weight tables. History and Nine-wide have pre-transform source
digests. The [generator replay](origins.md) checks those values and
recovers the categorical features that were saved as numbers.

| Source | Eligible | Typed categorical | Numeric with 2–16 levels | Missing features | Exact numeric copy | Flat regression prefix |
|---|---:|---:|---:|---:|---:|---:|
| Native | 5,718 | 0 | 4,564 | 0 | 3 | 5 |
| History | 7,997 | 0 | 6,394 | 100 | 1 | 3 |
| Nine-wide | 8,001 | 0 | 6,352 | 24 | 3 | 7 |
| Equal-weight | 3,987 | 595 | 476 | 0 | 0 | 1 |

Each cell counts tables. The low-cardinality check uses nonmissing values
in the original 3,072 context rows. The [upstream adapter](../../../../scripts/mixture367/pilot_recipe.py)
passes an empty category list. This preserves continuous codes even when
there are few values. A small support can also represent an ordered
measurement. Level counts alone cannot recover the original node types.
The [local development inputs](dev-inputs.json) have typed categorical
features on 33/48 tables and missing values on 11/48. Differences between
the raw pool and this panel matter even when the learner can read every file.

Seven tables have a numeric feature exactly equal to the outcome over all
4,096 rows. This is a shortcut risk, with no evidence that the generator
explicitly read query labels. Sixteen tables have constant regression
targets in the first 96 context rows. All full contexts are nonconstant.
In five Equal-weight tables a query class is absent from context but is
in the generator's declared vocabulary. All full query sets are admissible
under the v2 vocabulary policy. No labels are learned from the query set.

The v3 [training screen](../../../../scripts/mixture367/context_screen.py)
uses only context. It rejects exact copies over the original context and
a constant target at the shortest training stage. Classification retains
representatives for each observed class. Regression takes a prefix. A
rejection draws another table from the same source, or fails on exhaustion.
The schedule records the rejected ID, reason and position. Evaluation
tables stay unfiltered. Prior schedules still replay under their original
version. Query-label checks in the offline audit have no role in admission.

## Paired generator intervention

Run the [Long recipe](context-study.md) from fresh weights with v3.
For seed A it replaces one constant prefix. For B it replaces two target
copies and one constant prefix. Each seed has 896 tables per source.
Compare an unchanged view with a [new observation generator](../../../../scripts/mixture367/nominal.py).
Within a seed both have identical starts, table order, row and feature
counts, missingness, labels, optimizer and update budget. Only training
observations change. Both use the same unmodified validation views.

The generator independently samples two thirds of training positions, then
a fraction between 15% and 75% of continuous columns, retaining at least
one continuous column. It gives small discrete supports distinct unordered
tokens and an unseen token. For richer supports it fits quantile boundaries
to observed context features, samples between 2 and 512 bins and permutes
the codes. It preserves existing categorical columns and missing cells.
Grouping can discard predictive detail. The model still maps categories to
a standardized context-frequency rank and keeps at most 32 individual
levels per column. The packer permits up to 256 when configured explicitly.

During setup we stopped two draft runs at step zero. Their proposed random
seed depended on a payload digest covering labels. The actual runs seed
the transformation from a fixed namespace and the zero-based training
position. Query changes cannot affect the fitted mapping.

| Seed | View | Categorical tables | Categorical features | Tables with unseen query levels | Tables over the 32-level limit |
|---|---|---:|---:|---:|---:|
| A | Original | 133 | 1,929 | 0 | 0 |
| A | Nominal | 2,446 | 33,754 | 1,257 | 1,479 |
| B | Original | 130 | 2,196 | 0 | 0 |
| B | Nominal | 2,448 | 35,353 | 1,279 | 1,525 |

The [paired replay](paired-inputs.json) covers all 3,584 tables per
seed. The [packer audit](training-categories.json) measures what reaches
the model. The nominal transformation pooled 73,336 categorical query
cells on A and 75,967 on B. The original views pooled none. Only 15 tables
per seed have missing values under either treatment.
Matching the fraction of categorical tables does not establish a match
in category effects, cardinalities or missingness mechanisms.

## Does adding categorical observations help?

[Paired results](observations.json) · [Rule and lookup scores](mechanisms.json)
· [Verifier](observation_study.py) · [Balanced evaluation](evaluation-mix.md)

All models below use 768 updates at context length 96 and another 128
at length 512. The 384 synthetic evaluation tables have 512 context rows.
The real development split uses its original context. The first three
columns report mean Brier, Brier and normalized RMSE on the synthetic
tables. The final two report mean Brier on the real datasets. Lower is
better throughout.

| View | Synth binary | Synth multi | Synth regression | Real binary | Real multi |
|---|---:|---:|---:|---:|---:|
| Original A | 0.2587 | 0.5912 | 0.8023 | 0.2507 | 0.3491 |
| Original B | 0.2773 | 0.6166 | 0.8637 | 0.2731 | 0.3994 |
| Nominal A | 0.2808 | 0.6112 | 0.9276 | 0.2676 | 0.4264 |
| Nominal B | 0.3140 | 0.6439 | 0.9212 | 0.2793 | 0.4461 |

For the paired comparison, average the two changes on each table first.
Report mean error increases for classification and synthetic regression.
For real regression use median relative RMSE increase to account for the
different units across datasets. Resample datasets 10,000 times within
task, keeping seed pairs together. Intervals describe these draws,
conditional on our two training seeds.

| Nominal change | Error increase | 95% interval | Tables improved |
|---|---:|---:|---:|
| Synthetic binary | 0.0294 | [0.0089, 0.0518] | 14/38 |
| Synthetic multiclass | 0.0237 | [0.0156, 0.0319] | 73/199 |
| Synthetic regression | 0.0914 | [0.0713, 0.1128] | 37/147 |
| Real binary | 0.0115 | [0.0035, 0.0205] | 12/29 |
| Real multiclass | 0.0620 | [0.0185, 0.1055] | 1/7 |
| Real regression | 15.41% | [6.15%, 26.58%] | 0/12 |

The JSON reports gains, so signs there are reversed. Even among the 33
real datasets with categorical features only 10 improved. Replacing
measurements with shuffled bins also changes the numeric information
available to the learner.
This experiment tests that particular transformation. It leaves open the
value of more native generative processes with categorical causes.

One narrow gain is visible on the [binary lookup](lookup.py). With
16 categories and no distractors, mean accuracy across both label
mappings rises from 67.6% to 71.7% on A and from 69.1% to 76.8% on B.
With 11 distractors it changes from 54.3% to 54.6% and from 52.5%
to 50.5%. All 16 levels fit in the vocabulary. The extended evaluation
checks this failure with new draws across all three tasks.

## A separate generator with nominal causes

The [new prior](../../../../scripts/mixture367/category_effects.py)
draws a categorical cause and assigns a fresh intercept and a numeric
interaction to each level. It varies support size, level frequencies,
unrelated columns, noise and missingness. The response is generated before
observation loss. Classification thresholds are fitted on context alone.
Parameters, context rows and query rows have separate random streams.

The [diagnostic continuation](effect_control.py) starts from each v2
768-step model with its optimizer. It uses 256 updates on 1,024 freshly
generated tables, the same draws across seeds. Evaluate on 128 new draws,
the original 64 validation tables and 16 new draws per independent lookup
setting. The generator and the lookup challenge use different samplers.
The latter has balanced, deterministic, noiseless binary assignments.

| Seed | Fresh binary | Fresh multiclass | Fresh regression | Original multiclass | Original regression |
|---|---:|---:|---:|---:|---:|
| [A](effect-a.json) | 0.4567 → 0.4158 | 0.6881 → 0.6606 | 1.0443 → 0.9992 | 0.7214 → 0.7274 | 0.8419 → 0.8588 |
| [B](effect-b.json) | 0.4903 → 0.4354 | 0.6774 → 0.6211 | 1.0394 → 0.9842 | 0.7250 → 0.7680 | 0.8447 → 0.9118 |

Both improve on the new family and regress on the original multiclass and
regression checks. For a lookup among 12 columns with 64 levels, accuracy
finishes at 50.8% on both seeds. The optimizer can adapt to this generator.
A generator-only continuation does not resolve the generalization issue.
The diagnostic weights are discarded.

## Full-row A100 probe

The [probe](capacity.json) used revision
`81c70ae4ba00724d02dcd228da6b5b0526c7bf88`, seed 36701, schedule v3,
the nominal observation variant and activation recomputation. Training
started from scratch. Each of 800 synthetic tables contributed 3,072
context and 1,024 query rows. The widest table had 407 features. This
run used a 512-feature ceiling. It does not measure throughput at width
512 on every table.

| Measurement | Result |
|---|---:|
| A100-SXM4-80GB, FP32, 200 updates | 819,200 query targets |
| Staging, including rechecking the schedule | 40.12 s |
| Training call, including validation and saves | 179.38 s |
| Tables per second during that call | 4.46 |
| Peak allocated GPU memory | 1.536 GiB |
| Step 0 to 200 binary Brier, 5 tables | 0.4910 → 0.4565 |
| Step 0 to 200 multiclass Brier, 33 tables | 0.8094 → 0.7283 |
| Step 0 to 200 normalized RMSE, 26 tables | 1.0009 → 0.9552 |

The [CPU verifier](verify_capacity.py) checks recovered bytes, model and
schedule digests and repeats all 64 validation tables. The maximum absolute
difference in task means is below 0.000000006. The GPU peak is for this
model with one table processed at a time and gradients accumulated over
four tables. It is not a measurement of total device use or peak host RAM.

The wrapper reserved $1.86519224 per submission at the
[posted rates](https://modal.com/pricing), including a cent for transfer.
The first image initialization failed before a training call. The builder
override allowed the next submission to finish. Both reservations remain
in the shared ledger. Cumulative reservations reached $53.84228288 against
the $65 cap. Reservations are conservative estimates. A later billing snapshot on
17 December at 16:00 UTC showed $0.20058385 for the completed app and
no entry for the failed image setup. These are observed charges. Final
settlement, end-to-end MFU and full pilot qualification remain open.
