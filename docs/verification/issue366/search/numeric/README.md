# Numeric and medium-width classification coverage

**Freeze candidate 6 as the leading regular-width research recipe.**
All nine candidates passed the four fresh synthetic checks. Candidate 6
had the largest minimum margin, 1.86 percentage points. Retain the
previous fallback. Production remains on hold. TabArena metadata support
ties the prior reference result. Local classification feature matches
average 8.095 of 14 against 8.1975 for the matched native baseline.
Regression averages 1.2625 of three against 1.145. No learner ran.

[Decision](decision.json) · [Scorecard](scorecard.csv) · [Per-panel support](panels.csv) ·
[Frozen rules](frozen.json) · [Replay](replay.json) · [Reproduction](run.md)

## Four fresh panels from two independent inventories

Each percentage is the minimum over the four panels. The lower tenth uses
20 matched subsamples per panel. Probe support uses the weakest task and
panel. The reserved columns take the minimum over primary and lower-tenth
support after withholding four mechanism cells before ranking. They are
a sensitivity check, separate from the frozen decision. Eligibility also
requires 504 unchanged and 404 non-graph tasks among 1,008 deliveries.

| Candidate | C | C lower tenth | R | R lower tenth | Probe | Reserved C | Reserved R | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 88.41 | 86.32 | 84.28 | 83.24 | 81.60 | 86.34 | 83.88 | Yes |
| 2 | 86.73 | 86.52 | 84.28 | 83.24 | 81.60 | 86.17 | 83.88 | Yes |
| 3 | 87.29 | 86.30 | 84.28 | 83.24 | 81.23 | 85.96 | 83.88 | Yes |
| 4 | 86.54 | 86.49 | 84.28 | 83.24 | 81.13 | 86.16 | 83.88 | Yes |
| 5 | 86.55 | 86.43 | 84.28 | 83.24 | 81.69 | 86.13 | 83.88 | Yes |
| 6 | 86.93 | 86.86 | 84.28 | 83.24 | 81.23 | 86.50 | 83.88 | Yes |
| 7 | 85.61 | 86.28 | 84.28 | 83.24 | 81.69 | 85.98 | 83.88 | Yes |
| 8 | 85.98 | 86.52 | 84.28 | 83.24 | 81.69 | 85.97 | 83.88 | Yes |
| 9 | 86.73 | 86.45 | 84.28 | 83.24 | 81.69 | 85.98 | 83.88 | Yes |
| Breadth | 86.74 | 85.40 | 85.62 | 83.58 | 79.94 | 85.61 | 83.58 | No |
| Margin | 85.05 | 86.52 | 84.28 | 83.24 | 81.69 | 86.71 | 83.88 | Yes |

The [first inventory](audit-37110/stats.json) accepted 2,296 of 2,400.
The [second](audit-37130/stats.json) accepted 2,306. Each delivered 672
classifications and 336 regressions. ExtraTrees passed 1,584 and 1,590
of 1,600 proposed classifications. Each inventory had nine weak proposals.
Candidates 1–9 and Margin deliver 504 unchanged graph, 96 curved graph
and 408 other-family tasks. Breadth fails the unchanged share requirement.

The [reservation check](split/stability.csv) removed 96 proposals per
inventory before ranking. Candidate 6 replaced 145 and 169 delivered
tasks. Its minimum including lower tenths stayed above both floors at
86.50% and 83.88%. This checks coverage after exclusion. Actual learner
transfer is unmeasured.

## Probe behavior and diversity

The first two columns are mean percentages for classification / regression.
The remaining columns show the first / second inventories. Outside means
a point outside the anchor radius with GBDT improvement between 0.02 and
0.98. Structural cells combine family, task, requested and active widths,
operation, missingness, categorical fraction, rank and class count.
Behavior clusters use complete linkage with a maximum probe difference
of 0.05. Near pairs count all regression pairs within the same distance
among 56,280 possible pairs. Useful regressions use the same GBDT interval.
Hard regressions have improvement below 0.15 and can overlap with useful.

| Candidate | Probe C/R | Outside C/R | Cells | Clusters | Near pairs | Useful | Hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.18 / 85.46 | 20.12 / 15.08 | 692 / 685 | 597 / 609 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 2 | 83.62 / 85.46 | 20.68 / 15.08 | 692 / 686 | 598 / 609 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 3 | 84.09 / 85.46 | 20.36 / 15.08 | 693 / 683 | 597 / 611 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 4 | 83.88 / 85.46 | 20.82 / 15.08 | 693 / 685 | 599 / 609 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 5 | 84.00 / 85.46 | 21.00 / 15.08 | 693 / 685 | 600 / 606 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 6 | 84.07 / 85.46 | 20.50 / 15.08 | 693 / 686 | 599 / 611 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 7 | 84.00 / 85.46 | 20.34 / 15.08 | 695 / 687 | 602 / 607 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 8 | 83.96 / 85.46 | 20.77 / 15.08 | 691 / 691 | 603 / 608 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| 9 | 84.39 / 85.46 | 20.79 / 15.08 | 693 / 688 | 602 / 605 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| Margin | 83.83 / 85.46 | 21.18 / 15.08 | 689 / 690 | 603 / 603 | 2420 / 2033 | 251 / 248 | 8 / 14 |
| Breadth | 82.23 / 80.75 | 20.15 / 17.24 | 733 / 749 | 609 / 597 | 2032 / 2072 | 252 / 248 | 8 / 11 |

[All metrics](metrics.csv) include effective cluster counts, concentration,
discovery at 500 tasks, feature diagnostics, worker time and peak RSS.
Raw timings include the diagnostic workload under contention. They do
not measure GPU consumption or a production preparation rate.

## Open data

Each metadata count averages the number of profiles with at least five
matches over 100 resamples per panel. CC18 is part of OpenML. These
panels overlap. Only the last column uses actual sampled feature rows.
The counts cannot establish downstream predictive accuracy. No open
scores entered selection.

| Candidate | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| 1 | 274.74 / 80.00 | 46.81 | 37.41 / 20.00 | 29.00 / 11.00 | 8.26 / 1.26 |
| 2 | 274.95 / 80.00 | 46.80 | 37.39 / 20.00 | 29.00 / 11.00 | 8.05 / 1.26 |
| 3 | 274.59 / 80.00 | 46.74 | 37.23 / 20.00 | 29.00 / 11.00 | 8.25 / 1.26 |
| 4 | 275.57 / 80.00 | 46.88 | 37.64 / 20.00 | 29.00 / 11.00 | 8.02 / 1.26 |
| 5 | 275.52 / 80.00 | 46.87 | 37.55 / 20.00 | 29.00 / 11.00 | 7.95 / 1.26 |
| 6 | 275.00 / 80.00 | 46.84 | 37.51 / 20.00 | 29.00 / 11.00 | 8.10 / 1.26 |
| 7 | 276.24 / 80.00 | 46.91 | 37.62 / 20.00 | 29.00 / 11.00 | 8.13 / 1.26 |
| 8 | 277.20 / 80.00 | 47.10 | 38.36 / 20.00 | 29.00 / 11.00 | 7.99 / 1.26 |
| 9 | 275.39 / 80.00 | 46.88 | 37.64 / 20.00 | 29.00 / 11.00 | 8.17 / 1.26 |
| Breadth | 275.24 / 80.00 | 46.69 | 36.86 / 20.00 | 29.00 / 11.00 | 8.19 / 1.27 |
| Margin | 278.21 / 80.00 | 47.34 | 38.55 / 20.00 | 29.00 / 11.00 | 8.15 / 1.26 |

## Why these candidates

[The previous allocation](../balance/README.md) missed classification
stability on panel 37030. Across its 20 resamples, Margin matched
2,152 of 2,513 numeric-only observations. The independent reference
matched 2,346. At 17–32 active features the counts were 2,517 and 2,717
of 2,980. Observations repeat across subsamples. We used those gaps to
design this round and counted all 18 prior panels as development.

The 1,080-setting broad sweep and 1,125-setting refinement shared three
settings. Nine of 2,202 passed all 18 development panels. All nine used
12 neighbors, with the same regression inventory as Margin. Divide the
classification ranking position by each applicable multiplier before
filling the original, curved and remaining family quotas. A larger multiplier
gives earlier selection. Margin has multipliers of one.

| Candidate | Numeric only | 17–32 features | Over 32 features |
|---|---:|---:|---:|
| 1 | 1.25 | 1.10 | 0.95 |
| 2 | 1.20 | 1.10 | 0.95 |
| 3 | 1.25 | 1.15 | 0.90 |
| 4 | 1.20 | 1.15 | 0.95 |
| 5 | 1.15 | 1.25 | 0.90 |
| 6 | 1.15 | 1.20 | 0.95 |
| 7 | 1.05 | 1.15 | 0.90 |
| 8 | 1.10 | 1.10 | 1.05 |
| 9 | 1.05 | 1.10 | 0.95 |

The [shortlist](finalists.csv) retains five passing mean frontier entries
and seven passing worst-panel frontier entries. The full board has 290
mean and 39 worst-panel entries. All nine candidates and Margin matched
the [scalar review](review.json) across the 18 development panels.

## Reconstructed I2 timing

The [20 replays](i2-cost.jsonl) cover only five previously successful
addresses. Reusing the metadata cost scope within each request reduced
mean process CPU time on four draws. At address 4 it rose from 8.55 to
9.12 seconds. The fastest scoped mean was 0.82 seconds at address 9.
The run shared CPUs with other diagnostics. Keep the 0.75-second median
gate open and retain the earlier full-sample failures. No wrapper was
enabled in production.
