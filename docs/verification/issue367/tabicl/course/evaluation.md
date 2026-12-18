# Which mixture would you train next?

**75 minutes • Python 3.11 or later and NumPy • offline**

Freeze your answer to the first exercise before you open `errors.csv`.
You now have results from six synthetic training mixtures at the same
training budget, plus two fixed reference predictors. Give your principal
investigator a single recommendation. Distinguish the highest score,
the recipe to carry forward and the strength of the evidence.

## Read the data

Each row holds **aggregate errors on one real development dataset**.
Rows have anonymous numbers from 1 to 48. Each training recipe has two
columns, one per run. Suffixes a and b correspond to seeds 36701 and
36702. The unit you will resample is a dataset. The seeds are paired
measurements on the same data. The file contains neither training
examples nor individual predictions.

| Field or prefix | Meaning |
|---|---|
| task | Binary classification, multiclass classification or regression |
| constant | Class frequencies or target mean from labeled context rows |
| tree | Fixed boosted tree reference |
| released | Released TabICLv2, one predictor per task |
| 10000 | Original four-source control, one quarter per source |
| typed | All 10,000 tables from the new graph generator |
| blend | Half new graphs, each older source supplies 12.5% |
| more | Half new graphs, 22.5% Native, 12.5% History, 12.5% Nine-wide, 2.5% Equal-weight |
| pair | Half new graphs, 25% History, 25% Nine-wide |
| search | Single recipe chosen in the synthetic-only exercise |

The tree and the released predictor cannot be selected as training
mixtures. All six from-scratch candidates trained for 10,000 updates.
Throughout the exercise, keep unrounded numbers for decisions. Show
five decimal places in your tables.

## 1. Work out the score · 10 minutes

For a true class of zero, compare predicted probabilities [0.8, 0.2]
and [0.5, 0.5]. Compute the sum of squared differences from the one-hot
target for each. What is the relative reduction in Brier loss? What is
the symmetric skill when the second predictor is the baseline?

For constant error c and predictor error e, use (c − e) / (c + e).
If both errors are zero, return zero. The CSV holds Brier losses for
classification and root mean squared errors for regression. Explain why
you can average skill across these datasets more readily than raw errors.

## 2. Keep the two seeds paired · 15 minutes

Validate the header, row count and task counts. Verify that every error
is finite and nonnegative. Read the six candidates in the order shown
above. Create an array of shape (48, 6, 2) for datasets, recipes and seeds.

Calculate skill separately on each dataset for each seed. Find the row
and recipe with the largest absolute difference between these operations.

- Average the two skills.
- Average the two errors and then compute skill.

Explain why scoring an ensemble would require different data.

## 3. Compare task weightings · 15 minutes

Compute mean skill separately for the 29 binary, seven multiclass and
12 regression datasets. Give each task a third of the weight. Keep the
two seed results separately and then give them equal weight.

Repeat with equal weight per dataset. What does one multiclass dataset
weigh compared with one binary dataset under each rule? Rank all six
mixtures by the task-balanced score. Compute gaps to the tree and
released transformer under the same weighting.

## 4. Measure uncertainty · 20 minutes

Initialize `np.random.default_rng(36709)` once. In order, draw 10,000
bootstrap panels for binary, multiclass and regression. Within each
task, preserve row order and call `rng.integers(n, size=(10000, n))`
where n is that task's original dataset count. Reuse those indices for
every recipe and both seeds. Compute task-balanced scores in each panel.

For each of 15 pairs, subtract the second recipe from the first in the
same panel. Report each original seed difference and the mean difference.
Use NumPy's default linear quantiles at 0.025 and 0.975 for the 95%
interval. Also compute endpoints at 0.025/15 and 1 − 0.025/15 to allow
for all pairs. What does a positive lower endpoint support?

## 5. Make the decision · 15 minutes

Exclude any recipe more than 0.02 below the control on **any** of the
three task means. Choose the highest task-balanced score among the
remaining recipes. Break exact ties by the higher weaker-seed score,
then prefer the control. Use the original column order for any residual tie.

Call the result a clear winner only if the recipe also leads overall,
beats every alternative on both seeds and has a positive adjusted lower
endpoint against every alternative. Otherwise give a provisional choice.

Repeat the decision with each dataset removed in turn and on all 10,000
bootstrap panels, including the task rule each time. Which choices change?
Why are these counts inadequate for a claim about a new training population?

**Submit** a ranking table, the 15 paired comparisons, the choice and its
sensitivity, and one paragraph proposing the next experiment. Name one
variable you would change, one you would hold fixed and one observation
that would make you abandon your explanation.
