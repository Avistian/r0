# Can a transformer use the new categorical information?

Use the [historical generator revision](archive-pins.md) for the recorded
input receipts. Each check verifies the generator's exact source digest.

This development check uses 192 additional synthetic graphs. It tests
whether the model uses categorical values when predicting new rows.
It complements the [independent mechanisms](evaluation-mix.md) and
the real development comparison. A gain on tables from the training
generator alone cannot establish transfer to real data.

## Decisions fixed before drawing this panel

Use the [same graph generator](graph-training.md) with the recovery
driver on addresses 432–623 inclusive. These addresses are separate
from both the pilot (0–431) and the large training draw (768 onward).
Keep the first eligible proposal in each slot with at most 128 attempts.
Require all 192 slots and verify the four disjoint views of every table.
These tables live in a separate local directory, outside the training
publication and the archive sent to the GPU.

Use one view of each physical graph. Use window zero for the first 48
addresses, window one for the next 48 and so forth. Each block contains
all three target families, four width requests and four category
fractions. The design has 64 binary, 64 multiclass and 64 regression
tables. Each has 768 context and 256 query rows. Expect 144 tables with
categories and 48 purely numeric controls. Check the original features
and targets after loading each view. Verify that none of the file hashes
or raw graph identities occur in the training schedule.

Run the final 10,000-step checkpoints on identical inputs. Report
individual predictions as scores for each seed. Use frozen released
weights through the r0 implementation as a reference. Keep the
[separate architecture check](released.md) distinct.

## Three predictions to inspect separately

1. Use the original typed features.
2. Keep the context and numerical values fixed. Apply one common row
   permutation to the categorical columns of the query rows. This
   preserves each category count and the joint categorical combinations.
   Use the NumPy default generator seeded by `[36767, graph_seed]`.
3. Present the generator's numeric labels in place of typed categories in
   both context and query. This gives a second representation of the
   very same problem.

No predictor combines the outputs. The numeric-only inputs are identical
in all three cases. Report skill against the context constant, the drop
when shuffling categories, and the difference between typed and numeric
presentations. Use the existing Brier and RMSE losses and summarize by
task. A positive shuffle drop means those values help predictions, and
negative values mean the original combination hurt on this check.
Shuffling can also produce unlikely combinations with numerical inputs.
The result describes dependence on a group of inputs, without identifying
any one feature's causal effect.

Compare each final model trained on the new graphs with the control
trained on the original mix at its own scale. For the small model also
compare with [training on numeric codes](graph-training.md).
Keep matched seed differences together on every graph. Use 10,000
bootstrap resamples of graphs within task, width and requested categorical
fraction, preserving each cell's weight. Report paired 95% intervals.
The intervals describe uncertainty over this panel conditional on the
chosen seeds. They do not measure variation across training draws.

## Local reproduction

Use the [graph training paths](graph-training.md), the isolated official
environment and the original source archive. Keep `$OUT/graph-held`
separate from `$OUT/graph-candidate`. The two sets of validation tables
inside the training publication contain only S1 block 94.

```bash
set -euo pipefail
env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
  "$doc/recover_graph.py" --upstream "$SRC" --start 432 --stop 624 \
  --attempts 128 --out "$OUT/graph-held"
python "$doc/graph_holdout.py" --root "$OUT/graph-held" \
  --out "$OUT/graph-held.json"
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 \
  "$VCPU" -s -B "$doc/score_graphs.py" --root "$OUT" --label released \
  --out "$OUT/held-released.json"
```

For each paired condition, use the directory of its final export. For
example `label=paper-v2-10000-b` uses the last of the segments described
in the [control study](window-results.md). Each report is checked against
the schedule, weights and [replayed training receipt](source_effect.py).
The small-model controls use `cpu-v2-10000`, `cpu-v2-typed` and
`cpu-v2-codes`, each followed by `-a` or `-b`. The paper-size conditions
use `paper-v2-10000` and `paper-v2-typed` with the same suffixes.

```bash
python -u "$doc/score_graphs.py" --root "$OUT" --run "$run" \
  --label "$label" --out "$OUT/held-$label.json"
python "$doc/graph_contrast.py" --root "$OUT" \
  --families released paper-v2-10000 paper-v2-typed \
  cpu-v2-10000 cpu-v2-typed cpu-v2-codes --out "$OUT/graph-contrast-full.json"
```

## A check for repeated labeled inputs

[Repeated feature vectors](graph-diversity.md) can make a synthetic
task easy to solve by lookup. This panel was generated before the
additional training diversity screen. Keep every graph for the planned
comparison. As a sensitivity check, keep only graphs on which none of
the 256 scored queries have exactly the same features as a labeled row
in that view. Apply this mask to every predictor, including shuffled
and numeric-code predictions. Always define the mask using the original
typed input, independent of answers and predictions.

Report raw and task-specific scores, including the categorical shuffle
effect. Give the three tasks equal weight. The remaining set is no
longer balanced across widths or categorical fractions. Resample whole
graphs within task, with all seeds and conditions paired, for 10,000
draws. Also describe binary tables with explicit categories and a
minority share below 20% in the scored support, matching the
[real-data question](binary-transfer.md). Do not count regression
targets with two distinct values as binary labels. The minority results
use all such binary tables and are descriptive only.

The [input audit](graph-held.json) checked all four windows per graph.
The 192 selected windows have 49,152 queries. Of these, 7,365 repeat
a labeled input in the scored context and 4,828 have an exact answer
shared by every matching labeled example. In the 31 graphs below the
new training diversity minimum, 6,787 queries have a matching input.
Keep the 146 graphs with no exact matches at all as the extra check.
They include 44 binary, 51 multiclass and 51 regression graphs. Of
these, 107 have categorical features.

Among the 15 binary graphs with categories and a minority share below
20%, 1,221 of 3,840 queries match a labeled row with a unanimous
correct answer. Show a separate score on the eight graphs in this
group with no matches at all. The small number of graphs makes this
last result especially uncertain.

Reproduce with the [overlap analysis](graph_overlap.py), after running
the original predictions above. The comparison checks the same graph
identities, reported losses, fingerprints and weights for each method.
The full scores continue to include all 192 graphs.

```bash
python "$doc/graph_overlap.py" --root "$OUT" \
  --families released paper-v2-10000 paper-v2-typed \
  cpu-v2-10000 cpu-v2-typed cpu-v2-codes --out "$OUT/graph-overlap-full.json"
```

## How predictable are these graphs?

The [control results](graph-controls.json) include the
[linear and uniform five-neighbor predictors](paper_controls.py) and
the frozen boosted tree. Each predictor fits only the original 768
labeled rows and receives the same 256 query rows and category strings
as the transformer. No category grouping was required here. The largest
number of observed levels was 187. Verify the constant error in each
window and divide regression RMSE by the same context scale.

| Predictor | All 192 | Categorical 144 | No matches 146 | Binary, categorical and imbalanced 15 | Same group without matches 8 |
|---|---:|---:|---:|---:|---:|
| Linear | .36395 | .35800 | .33176 | .60538 | .53041 |
| Five neighbors | .30762 | .29890 | .25505 | .54476 | .45073 |
| Boosted tree | .42943 | .42984 | .39271 | .64836 | .69552 |
| Released TabICLv2 through r0 | .51670 | .51285 | .49169 | .72852 | .78537 |

The paired skill improvement of the reference over the tree was .08727
on the full panel, with a 95% interval of [.07332, .10214]. On the 146
graphs with no matches it was .09898 [.08273, .11804]. For the binary
tasks with both categories and a minority share below 20%, even simple
predictors benefit greatly from the inputs.

On the [11 real development datasets](binary-transfer.md) with the same
two properties, the official single-view reference scored .14990. These
are different graphs and datasets with different support lengths and
different inference wrappers. The large difference motivates checking
the strength of individual features. It cannot measure a training effect.

```bash
python "$doc/graph_controls.py" --root "$OUT" --out "$OUT/graph-controls.json"
```

## Comparing the original fixed source blends on the new tasks

The four-source transformer trained on the original files scored
[.40644 overall](graph-contrast-base.json), .41126 on seed A and .40162
on B. On the 144 graphs with categorical features, its mean was .41438.
Shuffling categorical query values reduced skill by .27907. Using typed
values instead of raw integer codes changed skill by −.00688, paired
95% interval [−.01463, +.00009]. Values can matter a great deal even
when representing the same levels two ways gives similar results.

On [146 graphs with no matching query](graph-overlap-base.json) the
mean was .36705. On the 107 such graphs containing categories it was
.37513, with a .21945 drop on shuffling. The reference through r0
scored .49169 and .48720 respectively. Both comparisons use fixed
weights from the same runs that predict on real development tasks.

The [source comparison](graph-contrast-sources.json) gave both older
alternatives small gains on all 192 graphs. Those gains shrank on
the [146 graphs with no matching queries](graph-overlap-sources.json).
The following changes are relative to the original four-source mix.
Each interval resamples entire graphs, preserving the pair of seeds.

| Training mix and evaluation set | Seed A | Seed B | Mean change | 95% interval |
|---|---:|---:|---:|---|
| 45% Native, all graphs | +.00009 | +.01268 | +.00638 | [−.00015, +.01410] |
| History and Nine-wide, all graphs | +.00001 | +.01184 | +.00593 | [+.00086, +.01163] |
| 45% Native, no matches | −.00168 | +.00069 | −.00049 | [−.00409, +.00286] |
| History and Nine-wide, no matches | +.00051 | +.00075 | +.00063 | [−.00287, +.00438] |

Seed B supplied almost all of the full-panel improvement. The subset
removes 46 entire graphs and changes their composition, so subtraction
cannot isolate the effect of copying a label. The [real comparison](source-results.md)
also favored the original four-source draw on both seeds. The gains here
alone do not support changing the training mix.

To repeat the check on all three original blends, use the same final weights and
seeds as in the [real comparison](source-results.md) and the additional
labels `paper-v2-native45` and `paper-v2-history-nine`, each followed
by `-a` or `-b`. This asks whether an existing ranking changes on a
different distribution of evaluation inputs. All three still trained
on the old source files. A separate experiment must retrain on new
inputs to measure the benefit of changing the training data.

```bash
for check in contrast overlap
do
  python "$doc/graph_$check.py" --root "$OUT" \
    --families released paper-v2-10000 --out "$OUT/graph-$check-base.json"
  python "$doc/graph_$check.py" --root "$OUT" \
    --families released paper-v2-10000 paper-v2-native45 paper-v2-history-nine \
    --out "$OUT/graph-$check-sources.json"
done
```

## Repeat after freezing the matched populations

Use the same 192 graphs for the four matched candidates. Each run
must have its verified 10,000-update checkpoint, exposure and learning
report. For each of `blend`, `more`, `pair` and `search`, compare both
seeds with the original equal control and with the all-graph model.
Check the publication digest against the training study before scoring.
Use the same disjointness check on identities, underlying problems
and payloads. Treat this as a secondary diagnosis. Only the fixed
development comparison determines the recommendation.

Set `RUN` to the final segment directory of each condition. Keep
the released-model and original-control results from the earlier
checks. For the all-graph condition use `mix=typed`.
Use `imports` from the [archive guide](archive-pins.md) for the frozen
generator. A new generator import can change a source digest even
when the graph bytes have not changed. The first verification of the
History and Nine-wide mix stopped on that check. The replay used
the original revision and verified the files before scoring.

```bash
PYTHONPATH="$imports" python -BP "$doc/score_graphs.py" --root "$OUT" --run "$RUN" \
  --label "paper-v2-$mix-$letter" --out "$OUT/held-paper-v2-$mix-$letter.json"
```

With both seeds present for every condition, reproduce the comparisons.

```bash
for check in contrast overlap
do
  PYTHONPATH="$imports" python -BP "$doc/graph_$check.py" --root "$OUT" \
    --families released paper-v2-{10000,typed,blend,more,pair,search} \
    --out "$OUT/graph-$check-matched.json"
done
```

The graph panel favors a particular generator and does not include
the new missingness or very wide tables. Better scores on it can
coexist with worse transfer to real datasets. Permuting categorical
values across queries tests sensitivity to those values, including
their relationships with other features. It cannot by itself show
that a particular encoder is better.

## What did the six recipes learn on fresh graphs?

The [paired results](graph-contrast-matched.json) and
[overlap audit](graph-overlap-matched.json) cover twelve final
checkpoints and one frozen reference. The first four columns report
skill on 192 synthetic tables, with 64 per task. The next column uses
the 146 tables without a query that exactly matches a labeled row.
The last shows the drop in skill after shuffling categories on the
144 tables that have them.

| Training data | All | Binary | Multiclass | Regression | No matches | Shuffle drop |
|---|---:|---:|---:|---:|---:|---:|
| Original equal | .40644 | .42265 | .29205 | .50463 | .36705 | .27907 |
| All graphs | .41712 | .44765 | .29095 | .51276 | .37392 | .25616 |
| Matched equal | .41635 | .45207 | .29305 | .50395 | .37754 | .26171 |
| Native-heavy | .42153 | .45616 | .29594 | .51249 | .38015 | .26483 |
| History + Nine-wide | .41812 | .44869 | .29523 | .51043 | .37892 | .25945 |
| Search challenger | .42084 | .45274 | .29833 | .51144 | .38079 | .26838 |
| Released TabICLv2 | .51670 | .56004 | .38407 | .60598 | .49169 | .22467 |

Relative to the original control the challenger gains .01439 with a
paired 95% interval of [.00695, .02187]. On the 146 tables without
matches, it gains .01374 [.00680, .02169]. Relative to graph-only
training, the respective gains are .00372 [−.00295, .00979] and
.00687 [.00262, .01120]. All intervals here are descriptive.

Native-heavy leads on all 192 graphs by .00069 over the challenger.
On the subset without matches, the challenger leads by .00064.
Both mixed recipes look promising here. The much larger difference
between all-graph training and the challenger on
[real development tasks](matched-results.md) illustrates why the
choice depends on transfer.
