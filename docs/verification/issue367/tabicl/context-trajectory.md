# Is the transformer still learning after 5,000 updates?

On the [corrected draw](context-replay.md), skill rose from **.32838 to
.34911**. Both seeds improved on the same 34 of 48 development datasets.
All six [original recipes](matched-results.md) also gained on each seed.
This is evidence that updates 5,001–10,000 helped. It gives no estimate
of the gain from the next 5,000 updates.

## Reconstruct the learning signal

Each cell compares two checkpoints on the same questions. Each training
seed has its own classifier and regressor. For each dataset use the one
applicable predictor. For classification use the sum of squared probability
errors averaged over rows. For regression use root mean squared error.
Convert each error E to skill (C − E) / (C + E), where C is the error of
the predictor that uses only the labeled class frequencies or target mean.
Average within each task first, then over tasks and seeds.

| Population | 5,000 | 10,000 | Gain | Seed A gain | Seed B gain | Paired 95% interval | Up on both / 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original equal | .31102 | .34301 | .03199 | .03499 | .02899 | .02076 to .04490 | 36 |
| All graphs | .30166 | .33174 | .03008 | .03528 | .02488 | .02267 to .03842 | 36 |
| Matched equal | .32112 | .34228 | .02116 | .01493 | .02739 | .01081 to .03263 | 35 |
| Native-heavy | .31707 | .34560 | .02853 | .02623 | .03083 | .01927 to .03977 | 32 |
| History + Nine-wide | .32430 | .34142 | .01712 | .01686 | .01738 | .00948 to .02504 | 30 |
| Searched draw | .32595 | .34954 | .02359 | .02290 | .02427 | .01619 to .03258 | 34 |
| Corrected repeat | .32838 | .34911 | .02073 | .02244 | .01902 | .01435 to .02807 | 34 |

Take 10,000 bootstrap samples within task using seed 36709. Resample
datasets with replacement, keeping the two checkpoints and both seeds
together. The intervals are descriptive, unadjusted for the seven looks.
They capture uncertainty across these datasets conditional on the two
training seeds. They do not quantify uncertainty across new banks,
panels or random initializations. These runs share training sources.
The corrected repeat redraws the same policy with random choices
independent of the reserved synthetic query rows. It is separate from
the six-way comparison.

## Where did the gain occur?

The released TabICLv2 single predictor scored .43225. Subtract the
corrected repeat's final score to get **.08314**. The last two columns
below give contributions to whole-panel differences. One binary
dataset carries weight 1 / (3 × 29), one multiclass dataset 1 / (3 × 7)
and one regression dataset 1 / (3 × 12). Multiply each dataset's
difference by its weight, then sum within each group.

| Partition | Datasets | Weight | Gain from 5,000 to 10,000 | Gap to released at 10,000 |
|---|---:|---:|---:|---:|
| All datasets | 48 | 100% | .02073 | .08314 |
| 3,072 labels | 29 | 51.96% | .00835 | .04559 |
| Fewer labels | 19 | 48.04% | .01238 | .03756 |
| At most 64 features and complete context | 33 | 77.52% | .01796 | .06624 |
| Wider or missing context values | 15 | 22.48% | .00276 | .01690 |
| Any categorical feature | 33 | 71.00% | .01445 | .04902 |
| Numeric only | 15 | 29.00% | .00628 | .03413 |
| Binary with minority below 20% | 16 | 18.39% | .00100 | .01423 |
| Other binary | 13 | 14.94% | .00176 | .01004 |
| Multiclass | 7 | 33.33% | .00892 | .02767 |
| Regression | 12 | 33.33% | .00904 | .03121 |

Keep each partition separate. The first pair, second pair, third pair
and last four rows each add to the same whole up to rounding. Context
means labeled inputs only. We measure minority share on labeled rows.
A categorical feature can occur on a narrow, complete table.

**Class exercise.** Does .04559 versus .03756 establish that long
tables are the main problem? Divide by the respective weights. Within
those groups the average gaps become .08774 and .07817. Both are sizable.
Group membership also varies with task, width and difficulty. A controlled
[next training experiment](context-training-plan.md) changes the number
of labels while matching the query targets and starting weights.

**Second exercise.** If the model exactly matched the released predictor
on every wide table and every table with missing labeled features, what
gap would remain? The answer is .06624. These tables matter for coverage,
but they account for about one fifth of the deficit on this panel. That
is a statement about the panel weights and losses. It does not establish
a cause or the effect of any training intervention.

## Run the calculations

From the checkout, with Python and NumPy, run the following command.
The same script works from the course directory with its two data folders.

```bash
python docs/verification/issue367/tabicl/context_trajectory.py
```

The script pins the three anonymous error files by digest and checks
dataset order, task labels, task counts, pairings and finite errors.
The halfway columns in [halfway-errors.csv](context-catalog/halfway-errors.csv)
use the seven row labels in the order shown above. The internal names
are `10000`, `typed`, `blend`, `more`, `pair`, `search` and `search-repeat`.
The suffix is the training seed, A for 36701 and B for 36702.

To reconstruct the new CSV from the retained private reports, set
`TABLES` to the local development cache. Use the repository environment.
The export verifies 28 saved prediction files on 40,837 queries each,
checks the two checkpoints share a training schedule, and reproduces
each stored error and the earlier endpoint CSVs. No prediction files,
private rows or outcomes accompany this public calculation.

```bash
D=docs/verification/issue367/tabicl
export PYTHONPATH="$D:src:scripts:scripts/mixture367:scripts/mixture366"
T=$(mktemp -d)
python -B "$D/context_trajectory.py" export \
  --root outputs/issue367-tabicl/identity --tables "$TABLES" \
  --out "$T/halfway-errors.csv"
cmp "$T/halfway-errors.csv" "$D/context-catalog/halfway-errors.csv"
```
