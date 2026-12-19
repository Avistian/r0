# Do class indices contain an unintended ordering?

The [typed sampler](typed_graph.py) calls the low-level graph generator
to retain the requested categorical feature types. The
[upstream graph wrapper](https://github.com/soda-inria/tabicl/blob/0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3/src/tabicl/prior/_graph_scm.py#L115-L152)
can also permute input columns and classification labels after sampling.
Our new graphs draw feature positions randomly and preserve the generated
label codes. The [input audit](check_graph_values.py) checks exactly
which indices get passed to the classifier. We should check whether
adjacent class codes describe more similar rows before using the draw.

## Decisions before examining the class geometry

Use one 3,072-row labeled context per physical multiclass training table.
Do not use the 1,024 query labels, the real development panel or any
predictions. Binary labels always form a single adjacent pair. Exclude
them from this check. Use all multiclass tables in the revised pilot,
the two original 10,000-table controls and the large new draw. Give
each table one vote.

Within each class, take the mean rank of each observed numerical
column, using midranks for ties. For explicitly categorical features
use the frequency vector of all levels observed in context. Omit
columns with missing context cells. For each column, measure the mean
squared distance between adjacent class summaries. Divide by the mean
squared distance over every distinct pair of classes and subtract the
ratio from one. Omit columns whose class summaries are identical.

If the class names were assigned uniformly at random, the expectation
would be zero. Positive values mean neighboring labels have more similar
inputs than a random pair. Average the statistic across the eligible
columns in each table. Also check class counts in place of input
summaries. This separate statistic detects ordered minority frequencies.

Report 95% intervals from 10,000 bootstrap samples of whole tables
within class count, with seed 36773. Keep omitted counts visible.
Show a deterministic independent relabeling as a control. Inspect the
pilot first. Flag an ordering effect for further investigation when it
reaches five percentage points in magnitude and the interval excludes
zero on the large draw. This is a practical diagnostic, with no change
to the accepted graph list or query membership. A result near zero
cannot establish that all class permutations are equivalent to a
trained classifier.

## What the first checks found

On the revised pilot, adjacent class codes had input summaries 5.49%
closer together than a random pair. The two original runs showed a
much smaller effect. These observations informed the training procedure
before the large new draw finished. The pilot alone cannot establish
the size of the effect in the new population.

| Draw | Multiclass tables analyzed | Input proximity | 95% interval | Randomized control | Class count proximity |
|---|---:|---:|---:|---:|---:|
| [Original A](label-order-a.json) | 5,339 | .0033 | −.0009 to .0078 | −.0009 | .0090 |
| [Original B](label-order-b.json) | 5,417 | .0014 | −.0029 to .0057 | −.0003 | .0036 |
| [Revised pilot](label-order-pilot.json) | 128 | .0549 | .0230 to .0873 | .0074 | −.0075 |

The first run of this check stopped on an original Equal-weight table
with seven declared classes and only five present. An empty class has
no sample mean. The revised check reports these original tables
separately. It never uses a query label to create a missing class
summary. The frequency comparison omits another 244 and 250 tables
respectively with exactly equal class counts.

Of 5,417 multiclass examples under the original A schedule, 78 had
at least one declared class absent from the support. Under B, 68 of
5,485 did. All came from Equal-weight. Eight and seven respectively
had only two observed classes despite the larger declared vocabulary.
The [exposure report](task-inputs.md) counts the actual task passed to
the predictor. A separate count of unseen answers found three query
targets on one A table, and none on B. The historical runs are unchanged.
The new graph draw requires every class in each support. Any class gap
there stops the audit.

## Which class index reaches the learner?

The [new schedule](../../../../scripts/mixture367/typed_schedule.py)
draws a single random permutation of the class vocabulary for each
assigned classification table using NumPy with seed `[36775, slot]`.
The order depends only on the predetermined address. It is the same
across retries, both model seeds, all four disjoint views, both model
sizes and both ways of encoding the features. Regression and validation
records have no such field. The schedule digest includes the exact
permutations.

For example, the three output indices at slot 769 correspond to the old
classes 1, 2 and 0, in that order. A row labeled 0 still has that label
and now maps to output index 2. Both the context encoder and the
classification loss use this mapping. The [training loader](../../../../scripts/mixture367/tabicl_train.py)
keeps each feature, category, target and row ID intact. The support
split uses the original row labels, so changing the vocabulary order
cannot move a row between windows. This applies only to the large new
draw. The earlier trials and the held-out inputs retain their original
vocabularies.

A local replay of the first 48 verified tables exercised all 192
windows. It checked the 98,304 classification context labels and
32,768 query labels, the first 32 classification permutations
(24 changed order), and the unchanged regression cases. Treat this
as a loader check. It measures no improvement in model quality.

## How to reproduce it

Use the [original schedules](replay-windows.md), the revised
[384-table draw](graph-diversity.md) and later the complete
[10,000-table publication](graph-training.md). The [audit](label_order.py)
uses FP64 for the summaries. As an additional diagnostic it permutes
the class summaries using a NumPy generator seeded by 36774 and the
first 64 bits of the episode file hash. This diagnostic permutation
has no role in training.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
for part in pilot a b
do
  python "$doc/label_order.py" --root "$OUT" --pool "$S1" --source "$part" \
    --out "$OUT/label-order-$part.json"
done
```

Run the same command with `part=fresh` after assembly. It checks every
class assignment against both scheduled orders and the original files.
The four passes in each run must use the same assignment per table.
The raw and presented summaries remain separate.
