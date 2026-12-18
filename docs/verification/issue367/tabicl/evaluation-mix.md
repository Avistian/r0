# A balanced evaluation for mixture development

These results describe the earlier shared transformer. The newer
[10,000-step models](window-results.md) pass the checks for comparing
training sources. Their [vocabulary test](vocabulary.md) repeats the
high-cardinality checks with the released model as a control.

The earlier transformer uses context labels
and can solve small category lookups in isolation. Irrelevant columns
erase most of that gain. With 320 categories the model loses to a constant
even when we identify the relevant column for it. Changing a single
vocabulary setting at inference did little to help.

[Reproduce](replay.md) · [Balanced scores](balance.json) ·
[All 24 cells per model](cells.json) · [Training study](observations.md)

## Three complementary checks

| Source | Composition | What it tests |
|---|---|---|
| S1 block 94 | 384 synthetic tables, 96 per training source | Transfer within the four generators |
| Independent synthetic draws | 192 tables, eight per mechanism and task | Which relationships the model can recover |
| Real development split | 48 datasets, 29 binary, seven multiclass, 12 regression | Transfer beyond the generators |

Never average the three panels together. All are development diagnostics.
The 48 real datasets have already influenced research decisions. The
reserved synthetic block and future real confirmation sets remain unused.

The [new synthetic panel](../../../../scripts/mixture367/tabicl_panel.py)
crosses every family with binary classification, four-class classification
and regression. Each draw uses 512 labeled context and 128 query rows.
Independent seeds generate parameters, context rows and queries. The
predictor receives no query labels. The evaluator also scores each model
with the same deterministic permutation of context labels per table.
Every model must match the ordered table hashes and baseline losses.

Each table contributes one score, (constant loss − model loss) divided by
(constant loss + model loss), with a zero for two zero losses. Higher is
better. Zero means equal to predicting the context frequencies or mean.
The score lies in [−1, 1]. A score of 0.1 means the loss ratio is about
0.82 on that table. The average score is not a percentage improvement.

Use multiclass Brier summed across classes for both classification tasks
and RMSE for regression. Synthetic RMSE uses context standard deviation
as the unit. The ratio is unchanged by a common scale. Average within
each task and family, then weight all 24 cells equally. On real data,
average by dataset within task, then weight the three tasks equally.

## Matched results

Both input policies used the same four-source blend, 896 updates, one
shared 1.93M transformer per run and the same two seeds. A and B change
initialization and training order. Nominal adds categorical transformations
during training. Each column below represents a separate trained model.

| Signal | Original A | Original B | Nominal A | Nominal B |
|---|---:|---:|---:|---:|
| Linear combination | 0.2247 | 0.0879 | 0.0424 | 0.0193 |
| Absolute value plus sine | 0.0301 | −0.0001 | −0.0036 | −0.0064 |
| Two useful columns among 72 | 0.0034 | −0.0120 | −0.0139 | −0.0107 |
| Lookup with eight levels | 0.0325 | 0.0128 | 0.0127 | −0.0035 |
| Lookup with 320 levels | −0.0215 | −0.0228 | −0.0194 | −0.0204 |
| Category × numeric interaction | 0.0276 | 0.0025 | 0.0158 | −0.0063 |
| Informative missingness | 0.0291 | 0.0013 | 0.0038 | −0.0015 |
| Unseen levels plus numeric signal | 0.1671 | 0.0510 | 0.0550 | 0.0224 |
| **Balanced synthetic** | **0.0616** | **0.0151** | **0.0116** | **−0.0009** |
| Better than shuffled context | 167/192 | 166/192 | 163/192 | 142/192 |
| **Real development** | **0.1404** | **0.0922** | **0.0711** | **0.0560** |
| Better than constant on real data | 46/48 | 33/48 | 41/48 | 34/48 |

The nominal policy reduced balanced synthetic skill by 0.0500 on A and
0.0160 on B. The mean paired difference was −0.0330 with a descriptive
95% interval [−0.0375, −0.0286]. The [calculation](panel_study.py) keeps
seeds paired and resamples the eight draws within every cell 10,000 times.
The interval describes draw variation conditional on these seeds. It
does not account for training variance or the choice of mechanisms.

The separate 200-update A100 capacity probe scored −0.0039 on the new
synthetic panel and 0.0450 on real development. Its training context,
number of tables and number of query targets differ from the CPU runs.

## What fails in the categorical tests?

The [query audit](category_slices.py) uses the loaded model's actual
packer. On [real development](evaluation-categories.json), 34 of 524
categorical columns across 10 datasets exceeded 32 retained levels.
Among 460,142 categorical query cells, 12,567 were pooled, 4,820 had a
new value and 1,960 were missing. The transformer represents all three
states with the same neutral scalar.

In the 320-level test every query category appears in context. A dictionary
built from the designated column and context labels recovers all targets.
The packer pooled 2,768 of 3,072 queries. Even the 304 retained queries
had negative mean skill on both original seeds (−0.0171 and −0.0248).
In the unseen-level test, 768 queries have new tokens and the generator
sets their category effect to zero. A numeric signal remains. A positive
score there provides no evidence of retrieving a new category's effect.

The [lookup controls](lookup_controls.py) preserve labels, values of the
relevant feature and all trained weights. We remove seven noise columns
or change only the inference vocabulary limit. The limit of 256 still
pools 64 of the 320 levels. Here are the [paired results](lookup-controls.json)
on the original observation policy.

| Levels | Columns | Vocabulary limit | A | B |
|---:|---:|---:|---:|---:|
| 8 | 8 | 32 | 0.0325 | 0.0128 |
| 8 | 1 | 32 | 0.2608 | 0.2649 |
| 320 | 8 | 32 | −0.0215 | −0.0228 |
| 320 | 8 | 256 | −0.0210 | −0.0215 |
| 320 | 1 | 32 | −0.0213 | −0.0491 |
| 320 | 1 | 256 | −0.0189 | −0.0265 |

These controls identify sensitivity to extra columns and category count.
Changing the number of columns also changes feature grouping. The test
cannot determine which internal layer causes the failure. A useful next
experiment would keep the four-source blend fixed and test a learned
categorical representation that preserves equality and distinguishes
missing from unseen values. Check both lookup widths and all three tasks
again before spending on separate mixture runs.

## Why keep a separate development score?

The [original protocol](../decision.md) stays unchanged and incomplete.
Six development datasets exceeded the frozen tree's 255-category limit.
A separate [tree diagnostic](check_reference.py) grouped rare levels on
those six. Four tables, including three of those six, have a
nonpositive gap between the simple and tree losses. Among the 44 positive gaps, dataset 46916 has a gap of
0.00003661. A Brier change of 0.0001 there shifts the three-task mean
by about 0.0364, larger than the 0.01 mixture margin.

For original seed B the tree-normalized diagnostic ranges from −9.136 to
0.270 when dropping one eligible dataset. The bounded score ranges from
0.086 to 0.101 when dropping one of the 48. This score keeps all datasets
and limits the influence of a narrow tree gap. It is an exploratory
measure. The frozen primary result remains unavailable.
