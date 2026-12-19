# Which examples actually changed?

Suppose a classmate says that reducing the graph fraction from 50% to
35% just replaces 1,500 examples. What else has to stay fixed for that
statement to hold?

The study fixes the **number** of tables for each task. For the five
corrected recipes, every scheduled position even has the same task,
number of classes and output permutation. Within those constraints the
search can select a different population and move a problem from one
position to another.

## Follow one comparison

Compare matched equal with the 35% challenger. Each has 10,000 tables.
The same counts below apply to both seeds. Start with one visit to
each table. There are four visits in a full run, with disjoint rows.

| What has to match | Count | What the next check removes |
|---|---:|---|
| Underlying source digest | 7,260 | 422 with different saved inputs |
| Saved input file digest | 6,838 | 2,477 with a different output order |
| Saved input, task and class order | 4,361 | 2,495 assigned a different training position |
| Same model input at the same position | **1,866** | Check all four positions within each batch next |

A source can be retained while its observation changes. For example,
the generator may produce the same table and we then mask features
before training. Identical file contents still allow different choices
of which output represents each class. A column of class probabilities
must be interpreted using that choice. Regression has no class order.

Of the 4,361 tables with both an identical saved input and an identical
output order, **2,394 are binary, 66 multiclass and 1,901 regression**.
Reassigning the same multiclass table to a different compatible position
can change the mapping from classes to outputs. Two-class problems have
only two possible permutations.

All four positions match in just **18 of the 10,000 updates on each seed**.
Seed 36701 has 5, 4, 8 and 1 such batches across the four visits.
Seed 36702 has 7, 3, 6 and 2. Compare these numbers with a controlled
substitution in the next table.

| Pair | Shared sources | Identical file and class order | Same position | Identical updates, A | Identical updates, B |
|---|---:|---:|---:|---:|---:|
| Matched equal / Native-heavy | 9,000 | 9,000 | 9,000 | 6,548 | 6,544 |
| Matched equal / History + Nine-wide | 7,500 | 7,500 | 7,500 | 3,158 | 3,163 |
| Matched equal / challenger | 7,260 | 4,361 | 1,866 | 18 | 18 |
| Graphs only / matched equal | 3,499 | 2,891 | 2,891 | 89 | 69 |
| Graphs only / challenger | 2,168 | 2,011 | 2,011 | 22 | 20 |

The first three columns count tables on one visit, with the same counts
on every visit. The final two columns sum the four visits over 10,000
updates. Seed A is 36701 and B is 36702.

This also explains a pair of totals in the [input audit](matched-publication.md).
Across the four **mixed** recipes, the 40,000 slots came from 14,014
distinct sources. Masking and other changes produced 14,510 distinct
files. A file can appear with multiple output mappings. Checking all
17,809 distinct combinations of file, task and class order covered
the four schedules.

Identical batches later in training can reach models with different
weights and optimizer states. Even an identical example can contribute
a different fraction of the task loss if the other examples in its batch
change. The [training weight exercise](training-weights.md) traces the
normalization. A score difference between the challenger and matched
equal belongs to the whole training recipe. It cannot isolate the effect
of lowering the graph fraction.

## What changes between seeds?

The two original control runs share 4,916 underlying sources. They
change their training population, initialization and order. The two
runs of each corrected recipe instead share all 10,000 sources and
their class orders. That controls population differences between seeds.
It also limits what we can learn about a new synthetic draw.

The original control uses an earlier convention for the vocabulary.
The [overlap report](course-overlap.json) gives source and saved-file
counts against that baseline. It leaves comparisons of assigned class
orders to pairs using the same convention. Similarity of the underlying
functions and equality of serialized bytes are different questions.
Two files with different bytes could even encode equivalent problems.

## Reproduce the comparison

In the instructor archive open `practice`. Leave the selected
`training-records.zip` and the five files in `other-training-records`
compressed. Run the following with Python 3.11 or later.

```sh
python -B course_overlap.py --out replay.json
python -c "from pathlib import Path as P; assert P('replay.json').read_bytes() == P('course-overlap.json').read_bytes()"
```

The [reader](course_overlap.py) checks file digests, the four
permutations of 10,000 tables, the expanded training schedule and the
original order hash. It then compares each pair and both seeds. These
archives contain training addresses. Auditing the original table
payloads also requires the synthetic pools. See the [replay guide](paired-stream.md).

In `between_recipes` select seed `36701` and pair `blend-search`.
Look up `sources`, `files`, `ordered` and `same_position`. The field
`unchanged_batches_by_visit` gives the four separate batch counts.
Repeat for seed `36702`. Finally compare `blend-more` and ask which
experiment comes closer to changing only a few sources.

The file codes are `10000` for the original control, `typed` for
graphs alone, `blend` for matched equal, `more` for Native-heavy,
`pair` for History plus Nine-wide and `search` for the challenger.
