# Development comparison over 24 references

The same 12 disjoint source inventories each supplied two reference
comparisons. All candidate counts are local to the specified grid.
The table reports each leading rule's worst margin over both tasks
and both scores, in percentage points relative to 85% and 80%.
The 90% ExtraTrees and 3% weak classification requirements also apply.
Every row passed those two quality thresholds.

| Grid | Proposed per inventory | Common rules | Best passing references | Worst margin |
| --- | ---: | ---: | ---: | ---: |
| [All four supplements](locks/shape-lock.json) | 2,400 | 144 | 22/24 | −2.18 |
| [Classifier rankings](locks/weight-lock.json) | 2,400 | 1,872 | 23/24 | −1.83 |
| [Wide class groups and rankings](locks/dense-lock.json) | 2,400 | 468 | 21/24 | −1.42 |
| [Context routing](locks/route-lock.json) | 1,200 | 35,100 | 18/24 | −4.24 |
| [History with 800 classification proposals](locks/single-lock.json) | 1,200 | 576 | 22/24 | −1.81 |
| [History with 824 classification proposals](locks/exposure-lock.json) | 1,200 | 288 | 23/24 | −2.20 |
| [History with both ordinary pools](locks/history-lock.json) | 2,400 | 294 | 24/24 | +1.53 |

**HOLD.** The 2,400-draw history screen has 245 rules passing all
24 references. Its leader uses 48 wide, 15 narrow, 12 masked and
24 skewed supplements. Classification uses radius multiplier 0.9 and
decay 0.5. Regression uses 1.12 and 0.85. It delivers 1,008 tasks from
2,400 proposals and cannot satisfy the walkthrough's 1,200-draw check.
The [full 432-rule shape frontier manifest](frontier.json) includes
settings that omit supplements. None passed all 24 references.
The other grids have separate controls and selection rules.

## Earlier history pilot

The [earlier pilot](pilot/sources.json) also passed the 24 synthetic
references. It used 9 narrow and 12 skewed slots. On the local features
it averaged 11.0463 classification matches versus native at 10.8075,
and 0.9471 regression matches versus native at 0.8375. House prices
still trailed native by 3.50 hits per 100 subsamples. Both missed
Sberbank housing. The [per-table report](pilot/features.csv) compares
two references per inventory and counts each inventory once.
The [metadata and feature panels](pilot/panels.csv) keep separate
reference scores. [Delivery receipts](pilot/deliveries.csv) count
the proposed population before any filtering.

[Interaction probes](pilot/gains.csv) covered 1,536 classification
and 768 regression deliveries from this pilot. Median improvement over
the additive model was 4.24 and 1.53 percentage points respectively.
Reference tasks gained 2.35 and 1.49 points. These are predictive
diagnostics of the generated tasks. The model comparison remains open.

## Frozen history rule replay

This is a replay on the same development inventories used to select the
rule. It provides no independent confirmation. Read the
[paired scores](locked/panels.csv), [actual deliveries](locked/deliveries.csv),
[feature hits](locked/features.csv), [interaction probes](locked/gains.csv)
and [source hashes](locked/sources.json).

| Minimum across 24 references | Classification | Regression |
| --- | ---: | ---: |
| Primary coverage | 88.04% | 87.46% |
| Tenth percentile across resamples | 86.53% | 86.54% |

Every inventory delivered 48 tables wider than 64 columns, 17–26 with
fewer than five columns and 12–14 with missing cells. At least
1,583 of 1,600 classification draws passed ExtraTrees. At most 20
were weak. Median pinned upstream generation time ranged from
0.097 to 0.228 seconds between inventories. Those times exclude
filtering and diagnostics. Reconstructed I2 remains a separate check.

| Mean feature or metadata matches | Frozen rule | Candidate 6 | Native |
| --- | ---: | ---: | ---: |
| Local classification, 17 tables | 11.0404 | 11.1771 | 10.8075 |
| Local regression, 3 tables | 1.0354 | 0.9492 | 0.8375 |
| CC18 classification metadata, 72 | 53.97 | 47.04 | 41.00 |
| TabArena classification metadata, 38 | 33.97 | 28.99 | 29.00 |
| TabArena regression metadata, 13 | 11.96 | 11.00 | 11.00 |

California housing averaged 41.79 hits per 100 subsamples versus
native's 21.83. House prices averaged **61.75 versus 61.92**.
Six inventories won and six lost on house prices. The observed mean
misses the required parity. Sberbank housing remained at zero for
all profiles. The 20 local feature tables establish no predictive
advantage. We have no feature-level evidence on the full metadata
collections. Median pairwise interaction gain was 4.15 percentage
points on classification and 1.51 on regression.
