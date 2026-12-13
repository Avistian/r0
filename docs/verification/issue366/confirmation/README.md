# Revised split passed 32 fresh synthetic comparisons

**Synthetic coverage PASS. Production HOLD.** Every one of 16 new
inventories delivered its full schedule, without replacements. Revised
split cleared the two coverage floors on 32/32 comparisons. Native
cleared 30/32. The closest Revised split result was 85.17% against
the 85% classification floor. Native had higher mean regression coverage.

[Locked plan](plan.md) · [Block outcomes](blocks.csv) · [All comparisons](measurements.csv)
· [Family, task and width](cells.csv) · [Totals](summary.json) · [Reproduce](run.md)

## Coverage

| Measure | Revised split | Native baseline |
| --- | ---: | ---: |
| Mean classification coverage | 88.80% | 87.22% |
| Mean regression coverage | 87.59% | 88.51% |
| Worst primary classification coverage | 85.66% | 85.14% |
| Worst primary regression coverage | 83.12% | 84.28% |
| Lowest classification 10th percentile | 85.17% | 84.35% |
| Lowest regression 10th percentile | 83.12% | 84.25% |
| Mean outside and learnable, classification | 13.86% | 12.81% |
| Mean outside and learnable, regression | 13.01% | 12.86% |

Each block was compared with two new synthetic anchors, each with a
separate native baseline. Both coverage values, the primary sample
and the tenth percentile over 20 samples, must reach 85% classification
and 80% regression. Native missed classification on block 74 panel 1
and block 83 panel 0. Means weight panels equally. The two comparisons
in a block share a candidate, and the 20 samples reuse observations.
They do not constitute independent training experiments.

Each panel starts with 1,200 anchor and 1,200 baseline proposals.
For each task we subset accepted tables to the smallest available count
among anchor, baseline and delivery. Counts ranged from 522 to 563 for
classification and 300 to 325 for regression. The primary draw uses
seed 366 and the repeated draws use 366 through 385. The neighborhood
radius is the distance from an anchor to its third other neighbor in
the standardized eight-feature space. Coverage measures how often
a candidate falls within that radius. The reverse measurement counts
the share of sampled tables outside the nearest anchor's radius with
GBDT lift in [0.02, 0.98].

## What reached the schedule

| Check | Result |
| --- | ---: |
| Proposed / accepted / delivered | 19,200 / 19,116 / 16,128 |
| Classification ExtraTrees acceptance | 13,143/13,184 (99.69%) |
| Weak classification before filtering | 55/13,184 (0.42%) |
| Weak classification delivered | 17/10,464 |
| Hard regression proposed / accepted / delivered | 58 / 30 / 22 |
| Delivered regressions below 0.15 lift | 22/5,664 (0.39%) |
| Tables with context missingness proposed / accepted / delivered | 144 / 144 / 48 |
| Active width above 128 proposed / accepted / delivered | 110 / 105 / 0 |

All 96,000 source hashes were distinct. Each candidate inventory used
720 graph and 480 other response proposals. Each schedule retained 504
native and 96 augmented graph responses plus 408 other responses.
The original and feasible-wide policies gave identical ordered schedules
on all 16 blocks. They have separate identities and share the same inputs.
Count each block once. The historical [block 64 refusal](../search/strata/paired-results/public/refusal64.json)
still applies to the original policy.

In [cells.csv](cells.csv), width is the observed feature count grouped
by inclusive upper bounds. The two tables delivered above 96 active
columns had 108 and 119. Low lift means below 0.02 for classification
and below 0.15 for regression. Missingness counts tables with at least
one missing context cell. These are selection counts. No learner ran.

## Limits and custody

The ranking library and recipe were frozen before the comparison.
No new mixture was fitted or selected here. The result does not resolve
the earlier reserved-mechanism transfer misses, real-feature coverage,
the scarcity of hard regressions or sustained input supply. Retain the
[other challengers](../handoff.md) for learner comparisons in #367.
The separate [crossed comparison](cross.md) checks all retained
challengers on these fresh anchors. It follows the assigned analysis.

The local archive `r0-366-confirmation-63eb1e02.zip` was extracted
and recounted with the public scripts. The block and comparison rows
matched after normalizing line endings. Its SHA-256 is
`63eb1e02f1b91cd62f09d55cce4d57c01224a5f42bafa37c6dca6b9842fd35e3`.
[Receipt digests](hashes.csv) bind each block to the archived decisions
and generated source hashes. See the [replay instructions](run.md).
