# Can a transformer use the new categorical information?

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
