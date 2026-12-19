# Many training tables contain categories. Few contain large vocabularies.

Count what the transformer actually received using its original
[packer](support_exposure.py). The corrected mixture produced
40,000 training views from 10,000 synthetic tables. The same source
appears in four windows with different labeled and query rows.
The two training seeds use the same set of windows. Count it once.

| Measure | [Training views](context-catalog/exposure-start.csv) | [Development tables](context-catalog/exposure-development.csv) |
|---|---:|---:|
| Binary tasks | 13,336 / 40,000 | 29 / 48 |
| Minority below 20% within binary | 6,876 / 13,336 (51.6%) | 16 / 29 (55.2%) |
| At least one categorical feature | 28,788 / 40,000 (72.0%) | 33 / 48 (68.8%) |
| Any feature with over 32 context levels | 1,274 / 40,000 (3.2%) | 10 / 48 (20.8%) |
| Categorical columns over that limit | 1,274 / 585,380 (0.22%) | 34 / 524 (6.49%) |
| Categorical query cells | 149,857,280 | 460,142 |
| Known, pooled | 87,888 (0.059%) | 12,567 (2.731%) |
| Novel in the query | 24,166 (0.016%) | 4,820 (1.048%) |
| Missing in the query | 1,588,062 (1.060%) | 1,960 (0.426%) |

The class proportions within binary tasks look fairly close. The
proportion of tasks that are binary differs by design. We trained on
approximately equal numbers of binary, multiclass and regression
tables. A training view has 768 labels and 256 questions. The
development inputs have 448 to 3,072 labels and 300 to 1,024 questions.
Repeated views of a table are dependent observations.

The packer ranks observed categories by decreasing context frequency
with a token tie break. It gives distinct codes to the first 32.
A pooled value occurred in context but fell below that cut. A novel
value never occurred. The packer records separate states for these
and for missing entries. The rank transformer receives the same
neutral scalar in all three cases.

## Match the number of examples

Use 256 questions in every case. Give binary, multiclass and
regression equal weight, averaging rates within each task first.
For a question with several categorical features count it once
if **any** of them is known and pooled or novel. Keep questions from
purely numeric tables in the denominator. This avoids giving a
table more weight just because it has more categorical columns.

| Labels | Population | Tables with over 32 levels in any column | Questions with pooling | Questions with novelty | Questions with either |
|---:|---|---:|---:|---:|---:|
| 448 | Training | 2.91% | 0.78% | 0.45% | 1.22% |
| 448 | Development | 15.59% | 6.38% | 10.27% | 12.79% |
| 768 | Training | 3.18% | 0.86% | 0.23% | 1.08% |
| 768 | Development | 19.33% | 10.19% | 11.48% | 15.86% |

At 768 labels the difference appears in every task type.

| Task | Eligible development tables | Training questions with either | Development questions with either |
|---|---:|---:|---:|
| Binary | 25 | 2.59% | 16.73% |
| Multiclass | 5 | 0.37% | 21.21% |
| Regression | 10 | 0.28% | 9.64% |

For [training](context-catalog/level-training.csv) take the original
40,000 windows and one random subset of 448 labeled rows per window.
For [development](context-catalog/level-development.csv) draw 32
permutations per table, separately shuffling the context and query
indices. Take prefixes without replacement. All 48 qualify at 448
labels. Eight are too short at 768. These repetitions reduce sampling
noise within a dataset. They provide no extra independent datasets.
The 768-label comparison includes just five multiclass datasets.

The [independent counter](level_coverage.py) orders tokens without
the model packer and reproduces all comparable counts on the original
40,000 views and the full development inputs. It uses no question
answers. Its totals include hypothetical pool sizes at capacities 64,
128 and 256. Even capacity 256 leaves 4,950 query cells with a known
level pooled in the original development inputs. Giving
more codes to seen values cannot reveal an unseen value's effect.

## How much of the observed performance gap is on these tables?

Reuse the [same predictions](context-training-results.md). Define
groups by the original context alone. Give a dataset from task type
*t* its original weight 1 / (3 × number of datasets of type *t*).
For each dataset multiply that weight by released TabICLv2's skill
minus the average skill of the two training seeds. Sum within group.
**Each column adds to the overall gap.** The rows are contributions,
so a small group may contribute little even if its own average error
is large.

| Explicit categorical context | Tables | Total weight | Start | Familiar Fixed | Familiar Varied |
|---|---:|---:|---:|---:|---:|
| None | 15 | 29.00% | .03413 | .03370 | .03300 |
| All fit within 32 levels | 23 | 50.66% | .03530 | .03486 | .03306 |
| At least one exceeds 32 | 10 | 20.35% | .01372 | .01395 | .01245 |
| All | 48 | 100% | .08314 | .08251 | .07851 |

Matching released performance exactly on the ten over-capacity
tables, leaving everything else unchanged, would still leave
**.06607** of the Familiar Varied gap, or **84.15%**. The descriptive
paired 95% interval for that residual is [.04415, .09044]. The
[decomposition](level_gap.py) resamples datasets within task 10,000
times with seed 36709 and keeps both training seeds together.
The [full results](context-catalog/level-gap.json) include every
contribution and interval. Displayed values are rounded.

This calculation cannot say how much the cap costs. Large-vocabulary
tables differ in other ways. Novel levels can occur even when the
observed vocabulary fits. A training change can also affect all tables.
The result supports studying high-cardinality coverage separately
while continuing the [fresh data comparison](scale-plan.md).
The [shuffle study](support-categories.md) isolates the assignment
of known levels at inference on controlled synthetic questions.

## Reproduce

Use the [same environment and paths](support-replay.md). Rebuild
the Start and development counts there. The following commands
recompute the remaining tables. They never submit a job.

```bash
python -BP "$doc/level_coverage.py" --runs "$ROOT/.." --pool "$POOL" \
  --out "$WORK/level-training.csv"
python -BP "$doc/level_coverage.py" --tables "$TABLES" \
  --out "$WORK/level-development.csv"
python -BP "$doc/level_gap.py" --tables "$TABLES" --out "$WORK/level-gap.json"
for file in exposure-start.csv exposure-development.csv level-training.csv \
            level-development.csv level-gap.json
do
  cmp "$WORK/$file" "$doc/context-catalog/$file"
done
```
