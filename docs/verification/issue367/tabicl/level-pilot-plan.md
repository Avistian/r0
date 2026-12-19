# Can a change to the graph requests supply more high-cardinality tables?

The [observed exposure gap](level-coverage.md) motivated this offline
pilot. A binary flag for the presence of categorical predictors missed
a substantial difference in their vocabularies. The current graph
supplement requests at most one feature above 32 levels per table.
The same input format can express more.

This is an exploratory test of a future data source, designed after
examining the development inputs. It does not enter the
[replacement bank](scale-plan.md), retrain a predictor, change the
selected mixture or use development rows to generate examples. Its
goal is a broader supply of candidates. A future selection would still
need to test difficulty, diversity, overlap, efficiency and transfer.

## Change one part of a graph request

Take a complete 96-position block of the [reference policy](../../../../scripts/mixture367/coverage_policy.py)
at unused indices 59,904 through 59,999. It covers the three tasks,
four width bands, four category allocations and both missingness
settings. There are 32 requests per task including 16 imbalanced
binary and eight harder regression requests. Keep the 24 purely
numeric requests as repeatability controls. Use the same graph seeds
in the paired conditions. Never share them with training.

For the [additional policy](../../../../scripts/mixture367/level_policy.py)
let *m* be the number of categorical predictors requested. Reserve
ceil(*m* / 4) of these predictors for more than 32 levels, up to eight.
Count existing large requests first. Uniformly choose any additional
positions from existing categorical predictors without replacement.
Give each a uniform choice of 64, 128, 256 or 512 levels. Fix those
choices across retries. The request keeps the task, class count,
width, location of every categorical variable, imbalance and difficulty
requirements and missingness rule. A level count is a requested size.
The number actually observed in 768 or 3,072 labeled rows can be smaller.

Run both policies on the same pinned upstream graph generator. It
creates the variables at their graph nodes. The accepted tables can
differ in features, relationships, outcomes and retry count. The
pairing applies to requests. The resulting problems may differ.
No observation is recoded after generation to manufacture extra levels.

## Record all attempts

Use the original [candidate screening](coverage_draw.py), a limit of
32 proposals per position in each condition and the first acceptance.
Record every refusal. An exhausted position has no replacement. Give
the two conditions the same proposal budget even when one succeeds
earlier. If a pair's requests are identical, regenerate independently
and require identical decisions and table bytes. Keep the raw data
and full logs private. Check the original generators and slot ranges
before drawing. The separate smoke test uses only addresses from
the next block, indices 60,000 through 60,095.

## Measure actual coverage

Check all four original 768-label, 256-question windows. Verify the
graph and file identities, context class support, category codes,
observed missingness, windows and labeled-row requirements. Require
all comparable counts to agree with the rank packer. Retain the
number of accepted tables, attempts, rejection reasons and wall
time by condition. Show the complete-pair counts separately.

The main outcome is the fraction of question rows with a known
pooled value or a novel category, counting a row only once. First
average the four windows of each table. Compare only positions
completed by both policies, averaging paired differences within
task and weighting the three tasks equally. Report a descriptive
95% interval by resampling complete pairs within task with replacement
10,000 times with seed 36709. Also report the count of tables with
an observed vocabulary above 32, pooled and novel cells separately,
the coverage of unchanged requests and the yield of requests for
large vocabularies. These measures are blind to query answers.
The pilot can demonstrate greater exposure. It cannot show that
the model needs the affected features or that transfer will improve.

The [five paired smoke tests](data-readiness.md#separate-generator-smoke-test)
exercise this procedure on separate positions.
