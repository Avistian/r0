# Give two architectures the same training examples

A percentage mixture does not specify a training run. Even two draws with the
same source percentages can supply different binary tasks, class frequencies,
column types or easy target aliases. To make a paired architecture comparison,
reuse each seed's exact table addresses, class orders, batches and row windows.

## Inspect a batch

Unzip the training record archive first. It includes a reader using only
the Python 3.11 standard library. The reader prints the four synthetic
table records in an update and their effective task types in the same order.

```sh
sha256sum --check SHA256SUMS
python -I course_stream.py --seed 36701 --update 1
python -I course_stream.py --seed 36701 --update 2501
python -I course_stream.py --seed 36702 --update 10000
```

Read `recipe.json` for both training specifications, input digests and
measured task counts. The files `36701.json` and `36702.json` keep one
record per table and four lists of zero-based positions. These are addresses
for the original synthetic rows. The archive excludes the rows, model
weights, monitoring sets, evaluation examples and labels. It cannot run
training on its own.

Every complete run has 10,000 updates with four tables each. Updates
1–2,500 use the first view of each table. At update 2,501 we switch
to the second view and shuffle the table order. The next two views
begin at updates 5,001 and 7,501. For each table we divide 3,072 labeled
rows into four groups of 768 and 1,024 query rows into four groups of
256. Within a run the four views use disjoint rows.

The `task_type` in a source record describes how its generator labeled
the task. The effective task uses the classes actually available to
the predictor. Some original multiclass records had two supported
classes. Keep the original record unchanged for replay. Use `effective`
to count how many binary problems the model really saw.

## Replay the training data in r0

Use the synthetic pool whose hashes match `recipe.json`. The original
control uses four S1 input directories. Corrected conditions use one
checked pool and the recorded archive and index digests. The source
revision and run condition in the receipt identify the implementation
and schedule. Installations and pool preparation are separate from
the offline exercise.

With the project environment and `src` and `scripts` on the Python
import path, use this pattern to inspect an update. Point `bundle`
to the extracted training records and `pool` to the corresponding
synthetic inputs. The example runs locally and makes no service calls.

```python
import json
from pathlib import Path
import sys

from mixture367 import nominal, tabicl_train

bundle = Path("training-records")
pool = Path("synthetic-inputs")
sys.path.insert(0, str(bundle.resolve()))
import course_stream

seed, step = 36701, 1
receipt = json.loads((bundle / "recipe.json").read_bytes())
expected = receipt["seeds"][str(seed)]
saved = json.loads((bundle / f"{seed}.json").read_bytes())
rows = course_stream.check(saved, expected)
for position, row in enumerate(course_stream.batch(rows, step), start=4 * (step - 1)):
    view, labels = tabicl_train.sample(pool, row, 768, 256)
    view, labels = nominal.training_view(view, labels, position, expected["spec"])
    print(position, row["window"], view.context_count, len(labels), len(view.classes))
```

Use these records only as training inputs. Rebuild the monitoring splits
separately from the pinned source and check the complete schedule digest.
Recompute the original pool, payload and training order checks before any
long run. Matching the address sequence alone cannot check a changed
file, category encoder or support partition.

## Decide what is allowed to change

For a first architecture comparison keep every input view, routing
decision, class ordering, batch size and evaluation split fixed. Keep
the number of updates and the optimizer fixed if both designs support
it. Report the memory, time and compute of both. If the architectures
need different optimizer settings or input transforms, record those
changes and interpret the comparison as a test of the complete systems.

A larger training population needs a new, checked draw. Repeating the
four windows cannot create more distinct tasks. Compare the next draw
with this one on source and task counts, support class frequencies,
categorical inputs, missingness, width, difficulty, aliases and disjoint
evaluation inputs before attributing a performance change to scale.
The [source inventory exercise](scale-stock.md) shows why even 19,833
unused candidates cannot fill a second 10,000-table bank with this recipe.
