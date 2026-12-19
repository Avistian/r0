# Which changes to the information in one transformer pass help?

Keep the original input path for the paired training experiment.
Normal ranks are worth checking on a fresh panel. The interval for
their gain includes zero. Appending group averages hurts classification,
particularly on the seven multiclass datasets.

## What stayed fixed

Use the classifier and regressor learned from scratch on each seed of
the [corrected draw](context-replay.md). Each dataset uses one of those
two models. Use the same 48 local development datasets, 40,837 queries,
labeled rows, original feature order, class order and temperature.
Average scores across the two seeds. Never combine predictions.

This is an exploratory follow-up. We designed the three transformations
after examining the original results. We recorded the plan before these
predictions. The SHA256 of the retained local plan is
`4383b0be85d94410004bbcd71b6a4b7fad1b6ad237a75b6b6d07c5fb7263f433`.
The original six-way comparison and the independent reporting panel
remain separate.

## Three transformations

* **Ranks** uses the empirical distribution of each continuous or count
  feature with at least 16 distinct observed values among labeled rows.
  If there are $n$ such observations, $L$ strictly below a value and
  $E$ equal to it, use $p=(L+E/2+0.5)/(n+1)$ and the standard normal
  quantile at $p$. Keep missing entries missing. No columns are added.
* **Levels** preserves the original columns. For a categorical feature
  with at least three observed levels, append a smoothed mean for each
  level. Missing values form their own group. Encode a probability for
  binary class two, all class probabilities in the original order for
  multiclass or the average target for regression. Use ten extra
  observations at the overall mean. On a labeled row exclude that row
  from both its group and the overall mean. On a query use the labeled
  rows only.
* **Bins** starts with Levels. It also appends group averages for
  continuous and count features eligible for Ranks. Assign a value to
  bin $\lfloor 16p \rfloor$, keeping missing entries together.
  Add categorical blocks before numeric blocks, in schema order within
  each type. Both transforms stop at the last whole block that fits
  within 512 columns.

[The implementation](single_views.py) takes an inference view. The
[fixture](check_single_views.py) changes labels, rearranges rows,
adds an unrelated query and rejects an episode containing hidden
answers. There is no model update on any development dataset.

### Why leave-one-out can still mislead a model

Suppose four labeled rows all have distinct categories and labels
`1, 0, 0, 0`. After removing each row, its category has no observations.
Its appended value is the mean of the other labels. The positive row
gets 0 and all three negative rows get 1/3. A query with a new category
gets 1/4 regardless of its hidden label. The visible pattern can thus
be strongly reversed within the labeled rows even though a row's own
label is excluded from its feature. This mechanism could contribute to the observed loss. The experiment
also changes feature width, so it cannot isolate the cause.

## Results

For each dataset let $c$ be the loss of the constant predictor from
the labeled rows and $e$ the model loss. Score $(c-e)/(c+e)$. Average
datasets within task and then give binary, multiclass and regression
equal weight. A zero score ties the constant predictor. Higher is better.

| One predictor | Binary | Multiclass | Regression | Macro | Gap to released |
|---|---:|---:|---:|---:|---:|
| Original | .17003 | .53201 | .34529 | .34911 | −.08314 |
| Ranks | .17127 | .54235 | .35382 | .35581 | −.07644 |
| Levels | .14551 | .35816 | .35156 | .28508 | −.14718 |
| Bins | .14024 | .37306 | .34469 | .28600 | −.14626 |
| Released TabICLv2 | .24284 | .61500 | .43892 | .43225 | 0 |

Pair datasets and seeds. Use 10,000 resamples within task with random
seed 36709. The intervals in the next table leave probability .025 / 3 in each
tail to allow for three comparisons.

| Change from original | Seed 36701 | Seed 36702 | Mean | Adjusted interval |
|---|---:|---:|---:|---:|
| Ranks | +.00612 | +.00729 | +.00670 | [−.00368, +.02024] |
| Levels | −.08278 | −.04529 | −.06403 | [−.13831, −.01038] |
| Bins | −.08484 | −.04139 | −.06311 | [−.13970, −.00500] |

Ranks meets the minimum gain of .005, improves both seeds and passes
the task guard of no loss greater than .02. The interval crosses zero.
It remains provisional. The individual task intervals printed by the
replay are ordinary 95% intervals. They give no evidence of a reliable
gain from Ranks for any one task.

On 16 binary datasets the rarer class accounts for under a fifth of
the labeled rows. Average recall on that class and specificity on the
other class separately over these datasets and both seeds. The
released predictor has one set of scores.

| Predictor | Minority recall | Specificity |
|---|---:|---:|
| Original | 15.19% | 99.14% |
| Ranks | 14.03% | 99.24% |
| Levels | 14.99% | 99.08% |
| Bins | 15.05% | 98.96% |
| Released TabICLv2 | 27.81% | 98.62% |

### Width and work

Each seed ran one CPU prediction per changed dataset. We also reran
both entire original panels and matched the original predictions.
For datasets with untouched inputs we reused the original output.
The times include transformation and prediction on the measured
machine. The rows cover different amounts of work. They cannot
establish a throughput ranking.

| View | Changed datasets | Fresh queries per seed | Median / max columns | CPU run seconds A / B |
|---|---:|---:|---:|---:|
| Original | 0 | 40,837 | 15 / 212 | 930.5 / 928.9 |
| Ranks | 42 | 35,175 | 15 / 212 | 816.7 / 811.0 |
| Levels | 30 | 25,800 | 21 / 511 | 750.9 / 752.6 |
| Bins | 47 | 39,813 | 30.5 / 511 | 1,349.9 / 1,347.8 |

## Reproduce the comparison

From the repository root in the verification environment run the
following commands. The first checks the inference boundary. The
second reads the [anonymous losses](context-catalog/view-errors.csv),
the original repeat and the reference. It checks the hashes, dataset
pairing and task counts, then recomputes all macro scores, differences,
seed results and intervals.

```bash
set -eu
DOC=docs/verification/issue367/tabicl
export PYTHONPATH="src:scripts:scripts/mixture367:$DOC"
python -BP "$DOC/check_single_views.py"
python -BP "$DOC/view_comparisons.py"
```

With the retained synthetic-only runs and the same local development
input directory, rerun all predictions with the command below. It checks
each dataset error against the public losses, counts all queries and
recomputes minority recall and specificity. It recomputes even the
unchanged inputs, so its timing will differ from the original run.
The released reference is documented in the [original
study](matched-results.md). Neither program downloads data.

```bash
set -eu
: "${TABLES:?directory with the original local development datasets}"
DOC=docs/verification/issue367/tabicl
export PYTHONPATH="src:scripts:scripts/mixture367:$DOC"
for letter in a b
do
  run="outputs/issue367-tabicl/paper-v2-search-repeat-$letter"
  while test -d "$run/continuation"
  do run="$run/continuation"
  done
  for mode in original ranks levels bins
  do
    python -BP "$DOC/view_replay.py" --tables "$TABLES" --run "$run" \
      --letter "$letter" --mode "$mode"
  done
done
```

Reproduce the width and work table from the [timing record](context-catalog/view-work.csv).
Each elapsed time runs from input transformation through prediction
or reuse. It excludes scoring and file access.

```bash
python -IB - <<'PY'
import csv
import hashlib
from pathlib import Path
from statistics import median

path = Path("docs/verification/issue367/tabicl/context-catalog/view-work.csv")
if hashlib.sha256(path.read_bytes()).hexdigest() != (
    "daf4f13416e4a4d2120203fef8df4cec318a2d6dac12a3c44f3474c30669fd36"
):
    raise ValueError("unexpected work record")
with path.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
for name in ("original", "ranks", "levels", "bins"):
    items = [r for r in rows if r["view"] == name]
    if [int(r["number"]) for r in items] != list(range(1, 49)):
        raise ValueError("incomplete or reordered view")
    fresh = [r for r in items if int(r["changed"]) or name == "original"]
    width = [int(r["width"]) for r in items]
    seconds = [sum(float(r["seconds_" + letter]) for r in items) for letter in "ab"]
    print(name, sum(int(r["changed"]) for r in items), sum(int(r["queries"]) for r in fresh),
          median(width), max(width), [round(t, 1) for t in seconds])
PY
```
