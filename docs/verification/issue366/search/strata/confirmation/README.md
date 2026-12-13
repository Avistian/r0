# Width confirmation on 48 inventories

**HOLD across all eleven full comparisons.** The nine-wide candidate
passed the [first six](../six/README.md) but missed one of the 32
references in its [full comparison](reduced-decision-47.json).
Keep the recipe and candidate 6 available. No learner or production
decision follows from these CPU tests.

The [original decisions](decisions.csv) use 72, 48 or 32 reserved
references according to the point at which each rule was frozen.
The exposure rule lacked a complete delivery on one inventory.
[Matched results](matched.csv) compare all profiles on just the
last 32 references, blocks 32–47. Each inventory has two references.
This subset cannot replace an original decision. All quantities below
are descriptive. The real datasets did not rank the recipes.

| Rule | Proposals | Coverage passes / 32 | Worst classification | Worst regression |
| --- | ---: | ---: | ---: | ---: |
| Nine-wide | 1,200 | 31 | 83.87% | 80.81% |
| Concentrated | 1,200 | 31 | 83.16% | 81.39% |
| Balanced | 1,200 | 31 | 83.55% | 81.39% |
| Exposure | 1,200 | 29 | 83.74% | 80.70% |
| Single | 1,200 | 28 | 83.82% | 82.91% |
| Route | 1,200 | 17 | 81.29% | 80.07% |
| History | 2,400 | 32 | 88.00% | 85.53% |
| Candidate 6 | 2,400 | 32 | 85.55% | 83.44% |
| Weight | 2,400 | 29 | 83.88% | 79.69% |
| Shape | 2,400 | 28 | 84.31% | 80.28% |
| Breadth | 2,400 | 28 | 84.31% | 80.28% |
| Dense | 2,400 | 24 | 81.33% | 78.77% |
| Strata | 2,400 | 21 | 82.52% | 78.43% |
| Native baseline | 1,200 | 30 | 83.41% | 82.65% |

Each worst value takes the smaller of primary coverage and the tenth
percentile across 20 resamples, then the minimum over references.
Coverage passes here exclude volume and the other gates. Native uses
its own acceptance filter. Breadth is a secondary shape comparison.

On classification reference 38130, the [independent recount](recount.csv)
found 449 hits out of 535. The 85% threshold requires at least 455.
The tenth percentile was 83.869%. All other nine-wide references passed.
The minimum ExtraTrees pass rate was 99.51% and the maximum weak rate
was 1.09% on 824 classification proposals per inventory.

Average local feature matches increased by 0.628 classification and
0.036 regression tables over native. California housing gained only
0.41 hits per 100 subsamples and lost on nine of 16 inventories.
House prices gained 3.19 hits. Sberbank stayed at zero. Median
interaction gains were 4.14 and 1.49 percentage points respectively
for classification and regression. See [per-table results](reduced-reserved/features.csv)
and [probes](reduced-reserved/gains.csv).

The [metadata frontier](frontier.json) retains all profiles for which
no other complete profile equals or improves all seven catalog counts
and improves at least one. Within 1,200 proposals, concentrated,
exposure and route are on the frontier. Across both budgets, dense,
history and strata are on it. Metadata and actual local feature
comparisons have different denominators. Neither tests predictive quality.

## Replay

Run the [width trials](../run.md), [concentrated trial](../concentrated.md)
and [nine-wide comparison](../crossfit.md) first. Use the decision file
names in the source column of decisions.csv. Then run

```bash
python "$S/matched_widths.py" "$O" "$O/matched"
python "$S/direct_coverage.py" "$O" "$O/matched/recount.csv"
```

The matched file reports minimum coverage, q10, ExtraTrees rate and
delivered shape counts, maximum weak rate and upstream median time,
and means for the other measures. The outside columns measure
learnable mass outside synthetic reference support. The control is
candidate 6. These columns are separate from the metadata frontier.

The 48-inventory comparison archive has SHA-256
`5793677bd93fd620bbd71eb1d40dd5094f4258909380d13802708afea3e0f2ec`.
It includes the original decisions, incomplete exposure results,
individual delivery ledgers and the paired comparisons. The rejected
pre-correction crossfit lock remains separate from the corrected one.

[Reconstruct the six open-data challenger pairs](learner-challengers/README.md) for exploratory learner comparisons.
