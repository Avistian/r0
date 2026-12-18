# Which mixture transferred best?

**Keep the four-source control for the next experiment.** Neither
alternative met the [planned criterion](screen-plan.md). The difference
with 45% Native was very small. Training only on History and Nine-wide
improved the independent synthetic score and lowered the development
point estimate on both seeds. The uncertainty still allows a small gain
on real tables.

Six runs completed 10,000 updates from scratch, two seeds per condition.
Each run trained a separate classifier and regressor with 56,097,233
parameters in total. Each scored prediction came from one transformer.
Averages below combine **scores**, never probabilities or predictions.

## The same 48 local development datasets

Skill is (constant error − model error) / (constant error + model error).
Use Brier score for classification and RMSE for regression. Higher is better.
Average across datasets within task, then equally across binary,
multiclass and regression. Both seeds use the same evaluation inputs.

| Training data | At 2,500 | At 5,000 | At 7,500 | At 10,000 |
|---|---:|---:|---:|---:|
| Four equal source shares | .28263 | .31102 | .33939 | **.34301** |
| 45% Native | .28683 | .31507 | .33807 | .34256 |
| 50% History, 50% Nine-wide | .27830 | .31251 | .33031 | .33373 |

The [released TabICLv2 reference](released.md) scored .43225.
The [tree baseline](window-results.md) scored .37913. The scratch
learner clears the development controls for a small screening study.
There is still a substantial performance gap. These results concern
the 48 development datasets and leave the protected evaluation untouched.

The [paired comparisons](screen-mixtures.json) use the final checkpoint.
Both candidates were above the control on average at 5,000 updates.
Choosing then would have given the wrong sign for the final point
estimates. Even at 10,000 updates the data cannot reliably distinguish
small gains.

| Final change from control | A | B | Mean | 95% interval | Adjusted 97.5% interval | Better on both seeds |
|---|---:|---:|---:|---|---|---:|
| 45% Native | −.00062 | −.00029 | −.00046 | [−.00442, +.00333] | [−.00504, +.00380] | 10/48 |
| History and Nine-wide | −.01168 | −.00689 | −.00929 | [−.02281, +.00128] | [−.02507, +.00243] | 13/48 |

The intervals resample paired datasets within task 10,000 times.
The adjustment covers the two planned comparisons. Both seed gains
and the adjusted lower bound would have to be positive. These intervals
condition on the two training runs per mixture. They leave variation
across new training populations and repeated development use unresolved.

### Which tasks moved?

Each entry gives seed A, then B, relative to the four-source control.
Categorical and numeric slices average datasets equally within each
slice. The task-balanced result above remains the planned comparison.

| Development subset | 45% Native | History and Nine-wide |
|---|---:|---:|
| Binary (29) | −.00339 / +.00880 | −.00372 / +.00235 |
| Multiclass (7) | +.00285 / +.00721 | −.02266 / −.00472 |
| Regression (12) | −.00133 / −.01687 | −.00866 / −.01831 |
| At least one categorical feature (33) | −.00181 / +.00009 | −.00782 / −.00444 |
| Numeric only (15) | −.00229 / +.00669 | −.00750 / −.00254 |

The [eight-predictor comparison](development-mixtures.json) also reports
raw errors, accuracy and ranks. Mean ranks were 1.24 for released TabICLv2,
3.41 for the tree, 3.93 for 45% Native, 4.09 for the four-source model
and 4.30 for History and Nine-wide. Ranks weigh datasets equally and
ignore the size of the gain.

### Do repeated feature vectors explain the gap?

The [row audit](graph-diversity.md) found 1,726 of the 40,837 development
queries had exactly the same features as at least one labeled row.
As a follow-up, [re-score the saved predictions](novel_queries.py)
on just the 39,111 queries without a labeled match. All 48 datasets
still contribute. Keep each prediction and the context mean or class
frequencies fixed. Recompute the model and constant errors on the
remaining queries before computing skill. The [results](unmatched-queries-base.json)
use the original task and seed weighting.

| Predictor | All queries | No exact labeled match |
|---|---:|---:|
| Released TabICLv2 | .43225 | .42403 |
| Four sources | .34301 | .33511 |
| 45% Native | .34256 | .33342 |
| History and Nine-wide | .33373 | .32517 |

The gap between released and four-source predictions was .08924
before the exclusion and .08892 afterwards. Both alternatives still
trailed the control on average. Exact matches during evaluation
explain little of this difference. This check cannot determine the
effect of training on tables dominated by repeated inputs.

After the [local replays](replay-windows.md) and
[row audit](graph-diversity.md), run the following command.

```bash
python "$doc/novel_queries.py" --root "$OUT" --tables "$TABLES" \
  --reference "$BASE/reference.json" --scale paper --mixes 10000 native45 history-nine \
  --out "$OUT/unmatched-queries-base.json"
```

## Do synthetic scores predict this choice?

| Training data | 96-table synthetic validation | 192 independent synthetic tables | Change on the 192, A / B |
|---|---:|---:|---:|
| Four sources | .44874 | .45903 | baseline |
| 45% Native | .44556 | .46646 | +.02469 / −.00982 |
| History and Nine-wide | .44420 | .47597 | +.02117 / +.01272 |

The [History and Nine-wide change](paper-history-nine-effect.json)
on independent synthetic tasks was +.01695 with a paired 95% interval
of [+.01093, +.02302]. Both seeds improved on synthetic regression
and multiclass tasks, while both declined on the corresponding real
tasks. The [45% Native change](paper-native45-effect.json) varied
in sign across training seeds. Neither synthetic measure alone is
a reliable basis for choosing among these runs.

On another [192 graphs from the new generator](graph-holdout.md#comparing-the-original-fixed-source-blends-on-the-new-tasks)
History and Nine-wide gained .00593 over the control. On the 146 graphs
where no query input appeared in context, the gain was .00063, with
a paired interval spanning zero. This third synthetic comparison uses
the same six trained models.

All six runs beat the simple linear and five-neighbor baselines on average
on the development panel and benefited from the correct context labels
on independent synthetic tasks. Each two-seed comparison passed the
three [screening checks](screen-plan.md). The source switch also
changes task frequencies, widths and explicit feature types.
It cannot isolate the effect of any one generator feature.

## Recheck the runs

Each schedule uses 10,000 physical training tables, 40,000 disjoint
views and 10,240,000 query targets. A batch that includes both tasks
updates both predictors. The table links the data checks and checkpoint
replays. The [local workflow](replay-windows.md) recomputes the aggregates
from the retained runs and private development predictions.

| Condition | Classification updates A / B | Regression updates A / B | Training windows | Learning curves | Real transfer |
|---|---:|---:|---|---|---|
| Control | 9,816 / 9,812 | 8,428 / 8,424 | [A](paper-v2-10000-a-windows.json) / [B](paper-v2-10000-b-windows.json) | [A](paper-v2-10000-a-learning-10000.json) / [B](paper-v2-10000-b-learning-10000.json) | [Paired](paper-v2-10000-real-10000.json) |
| 45% Native | 9,837 / 9,849 | 8,309 / 8,227 | [A](paper-v2-native45-a-windows.json) / [B](paper-v2-native45-b-windows.json) | [A](paper-v2-native45-a-learning-10000.json) / [B](paper-v2-native45-b-learning-10000.json) | [Paired](paper-v2-native45-real-10000.json) |
| History and Nine-wide | 9,863 / 9,862 | 8,191 / 8,119 | [A](paper-v2-history-nine-a-windows.json) / [B](paper-v2-history-nine-b-windows.json) | [A](paper-v2-history-nine-a-learning-10000.json) / [B](paper-v2-history-nine-b-learning-10000.json) | [Paired](paper-v2-history-nine-real-10000.json) |

The [next experiment](graph-training.md) changes the synthetic draw
itself and keeps this four-source control fixed. It is a separate
exploratory comparison.
