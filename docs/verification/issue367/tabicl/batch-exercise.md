# Follow the first four tables through training

These are the four actual synthetic tables at update 1 of seed 36701.
The later visits usually occur in different batches. Each visit uses
a different group of 768 labeled rows and 256 query rows. These files
contain the inputs after the training task and class order were set,
before the network's input processing. The labels used to compute query
loss live in separate answer files.

Every example here contributed to the fitted weights. Use this exercise
to understand the training data. A good prediction on these rows cannot
establish transfer or justify a training mixture.

## 1. Predict what changes

Pick the first table. Before opening the other files, decide which of
the following should stay the same when it returns.

- The number, types and order of features
- The class vocabulary for classification
- The labeled rows
- The frequency of each label
- The position within a four-table update

Run the following command from the extracted examples directory with
Python 3.11 or later. This step uses only the standard library.

```sh
python -I course_rows.py
```

Read `batch.json`. The updates and positions start at 1. Window numbers
start at 0. Take the second visit's update and look it up in the companion
training records. From that directory, replace the example update below
with the number you found.

```sh
python -I course_stream.py --seed 36701 --update 2501
```

Check the entry at the recorded position against the table's `identity`,
`sha256` and window number. The table identity describes a physical
problem. A row ID is local to that problem. Two tables can use the same
row ID for unrelated examples.

## 2. Open one visit

`table-1-window-0.json` contains the predictor input. Category levels
are strings, numbers remain numbers and missing cells are null. Find
the 768 labels in `context_targets`. Confirm there is no query target
in this file. Keep `table-1-window-0.answers.json` closed for now.

Across the four windows, the reader checks that the 4,096 row IDs for
each table are distinct. It counts missing cells and categorical
features separately. A query with a previously unseen category has at
least one nonmissing level absent from the same feature in that
window's labeled rows. A level appearing in another window cannot
help the model on this visit.

## 3. Make one prediction without seeing the answers

This optional CPU exercise needs the companion predictor directory
beside this directory and the Python environment described in the
predictor's README. Use the same recipe and seed as `batch.json`.
The example assumes the predictor directory is named `predictor`.
Run the commands from the examples directory.

```sh
python ../predictor/predict.py --weights ../predictor --input table-1-window-0.json > predictions.json
python -I course_rows.py --table 1 --window 0 --predictions predictions.json
```

The second command opens the answer key. It checks query order and
class order before scoring. The constant predictor uses the labeled
class frequencies or the labeled target mean. The loss is the mean
sum of squared class probability errors for classification and root
mean squared error for regression. Higher symmetric skill is better.

```text
skill = (constant loss − model loss) / (constant loss + model loss)
```

Use zero when both losses are zero. This development metric differs
from the training objective. Cross-entropy and quantile loss supplied
gradients during training. Neither the 16 views here nor a new split
of these four tables would give an independent test.

## 4. Check the boundary

On a disposable copy, change the ID of one query or paste an answer
into a query row. Running the reader again should fail its file check.
The file hashes guard against accidental changes. They cannot establish
the origin of data from an untrusted source. Keep the original ZIP and
compare its digest with the delivery receipt.
