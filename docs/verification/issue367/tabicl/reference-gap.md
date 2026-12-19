# Could choosing a different mixture close the gap?

A recipe can win a training comparison while every tested recipe is
still well behind a released predictor. This diagnostic asks how much
flexibility it would take to close that gap **on the same 48 datasets**.
It uses only the saved errors. Keep the original ranking, including the
task guard, fixed throughout.

## Before doing the calculation

Which result would persuade you to spend the next training allocation
on another set of similar mixtures? Which would point you toward a
different training schedule, generator, model size or architecture?

Pick one of these hypotheses and write down a result that would change
your mind. Only then open the instructor's output. The researcher added
this check after seeing the original and graph-only results and before
seeing any of the four new mixed conditions. It is exploratory.

## Four choices, progressively more information

Convert each error to symmetric skill against the constant on the same
dataset. Start with one number per dataset, recipe and training seed.
In the first three choices average the two **scores** for that recipe.
Keep each dataset's query examples together.

| What can we choose after seeing the answers? | Calculation |
|---|---|
| One recipe for all datasets | Take the maximum of the six task-balanced scores, before the task guard. |
| A recipe for each task | Within each task, take the best of the six dataset averages. Average the three best scores. |
| A recipe for each dataset | On each dataset, take the best of the six seed means. Average within tasks, then across tasks. |
| A recipe and a seed for each dataset | Take the highest score among all twelve runs on each dataset. Average within tasks, then across tasks. |

A maximum taken later in this table cannot give a lower score. Each
choice remains free to repeat the previous one. None combines model
predictions. The last three choices use the correct answers to decide
what to use. Treat them only as upper bounds for choosing among these
particular runs on this panel. They give no bound on a new training run,
a new mixture or future data. They do not measure a deployable selector.

### A worked example with one task and two datasets

| Dataset | Recipe A, seeds 1 and 2 | Recipe B, seeds 1 and 2 |
|---|---:|---:|
| First | .8, .2 | .3, .3 |
| Second | .1, .1 | .9, .3 |

The seed means for A are .5 and .1. For B they are .3 and .6. Recipe B
wins as a fixed choice at .45. Choosing the task gives the same answer
because there is only one task. Picking A on the first dataset and B
on the second gives .55. Also selecting a seed gives .85. All the trained
parameters stayed fixed. The difference comes entirely from answering a
more permissive question.

## Compare with the fixed predictors

For **each** of the six recipes, subtract the tree score and the released
TabICLv2 score separately on each dataset. Each reference has a single
prediction for each example, so use the same reference for both seeds.
A positive difference favors the trained recipe. For each of these
twelve fixed comparisons the script reports both seed differences,
the three task differences, the overall mean and the number of datasets
with a strict gain on both seeds.

Draw 10,000 paired bootstrap samples of datasets within tasks. Keep the
two training seeds together and use the same sampled indices for every
predictor. Compare the 95% interval with the wider interval between
quantiles .025/12 and 1 − .025/12. The second allows for all twelve
reference comparisons. The original fifteen recipe comparisons have
a separate adjustment. Neither adjustment removes the effect of repeatedly
studying the same development datasets. The hindsight bounds are descriptive.

## Reproduce the check offline

Keep `course_gap.py` and `course_replay.py` together. Use Python with
NumPy, the complete `errors.csv` file and its SHA-256 from the verified
decision. The destination file must be new.

```sh
python course_gap.py errors.csv --sha256 "$CSV_SHA256" --out gap-recheck.json
```

Read `fixed_score` first. In `hindsight` the three successively more
flexible choices are `task`, `dataset` and `dataset_seed`. For each
one, `delta` gives the task-balanced score minus the reference score.
The `below` field counts datasets with a strictly lower score. A positive
mean can coexist with many individual losses.

If even the last choice trails a reference, switching among these exact
predictors at dataset level cannot catch it here. If it exceeds a
reference, the calculation still offers no method for picking that
predictor using only the labeled context. Either result leaves the
performance of newly trained models open.
