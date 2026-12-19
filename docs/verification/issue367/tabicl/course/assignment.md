# Which mixture earns the last two training runs?

**30 minutes • Python 3.11 or later • standard library • offline**

You have already allocated compute to five recipes. One pair of runs
remains. Each recipe contains 10,000 synthetic tables with 3,334 binary,
3,333 multiclass and 3,333 regression tasks. Choose a sixth recipe
**before** you see how the models perform on real datasets.

Hand in a one-page recommendation. Use only `candidates.jsonl`. Each of its
72 lines contains one candidate. Save your proposal before opening the
worked solution in `proposal.ipynb` or running `python proposal.py` from
this folder. The solution uses no external services.

## 1. Understand the choice · 5 minutes

The grid has three shares of new graphs (35%, 50%, 65%), three allocations
of the older sources, two width preferences, two difficulty settings and
two rates of extra masking (6%, 28%). Read `policy` for the settings and
`pools` for the actual number of tables from each source. Add the four
new sources `fresh`, `rare`, `supplement` and `wide` together.

Pick two records that differ only in masking policy. Compare
`counts.masked` and `counts.missing`. Why does multiplying the declared
percentage by 10,000 give the wrong answer? The mask assignment applies
to eligible sources before selection. Some tables already have missing data.

## 2. Establish eligibility · 8 minutes

The first five counts also contribute to the breadth score. A table can
satisfy multiple criteria. All counts refer to physical training tables.

| Count | What it measures | Minimum | Breadth target |
|---|---|---:|---:|
| typed | Explicitly categorical input | 5,000 | 6,500 |
| missing | Missing values among labeled inputs | 800 | 1,800 |
| narrow | At most 4 features | 150 | 450 |
| wide | More than 64 features | 200 | 800 |
| imbalanced | Binary minority count at most 612 of 3,072 labels | 1,334 | 1,667 |
| Minimum hard count across the three tasks | Hard on both checks | None | 250 |

Require at most 166 simple binary tasks and at most 33 two-level
regressions. Require at least 1,667 useful tables in **each** task and
at least 1,000 physical replacements against each existing corrected
draw in `replacements`. If every candidate fails, stop and say why.

A useful task reduces loss by 2% to 98% relative to a constant on each of
two support-only checks. Hard tasks reduce loss by at least 2% and less
than 15% twice. Simple binary tasks are ones a single split solves
unusually well on both checks. The task counts are in `tasks`.

## 3. Rank the eligible candidates · 12 minutes

For breadth, divide each of the six counts by its target, cap each result
at one and take their mean. The other four terms use 32 historical
synthetic panels. They measure how often a fixed-size draw from the
candidate covers a reference table's neighborhood. The neighborhood
extends to the third nearest other reference table. If three of eight
candidates are inside, drawing three without replacement hits at least
once with probability 1 − C(5, 3) / C(8, 3). Compute that value by hand.

Take the smaller classification or regression value **separately for
each coverage term**. The weaker side may change across terms.

| Score component | Meaning | Weight |
|---|---|---:|
| shape | Eight input summaries | 35% |
| behavior | Four simple model scores | 20% |
| joint | All twelve together | 20% |
| shape_q10 | Tenth percentile of shape coverage across panels | 10% |
| breadth | The six capped ratios | 15% |

Maximize the weighted sum. Break exact ties by the alphabetically first
recipe key. Submit the first two keys, both scores, the difference and the
winning recipe's source counts. Explain what happens if breadth is omitted.

## 4. Make a prediction · 5 minutes

Write down one expected improvement on real datasets and one plausible
failure. Choose the decision metric, define a task regression that would
rule out a recipe and explain what the second seed will tell you. Hand in
that prediction before viewing any model score. A coverage score describes
a distribution of tasks. It cannot establish that a transformer learned
from those tasks.
