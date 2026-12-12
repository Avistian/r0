# How much of the original response law survives selection?

**Keep the previous fallback. No new allocation qualifies.** Margin kept
exactly half of all delivered responses unchanged and cleared both primary
coverage floors on all four new panels. Its classification lower tenth fell
to 83.82% on panel 37030. The minimum is 85%. Wider proposals helped open
metadata coverage but made stability worse. Keep [Useful](../effective/README.md)
as the separate regression research leader.

[Decision](decision.json) · [Frozen choices](frozen.json) · [Panels](panels.csv) ·
[Family contributions](families.csv) · [CPU supply and batching](batching.md) ·
[Replay](run.md)

## Four fresh panels, two distinct deliveries per policy

Scores below are minima in percent. C and R denote classification and
regression. Each lower tenth uses 20 matched subsamples. Probe support
uses the weakest task and panel. Counts show unchanged graph, curved
graph and other-family deliveries for inventory one. The second inventory
uses the same quotas except for the unconstrained Breadth controls.
Eligibility requires both primary and lower-tenth support, raw quality,
1,008 deliveries, 504 unchanged and 404 other-family tasks.

| Policy | C | C lower tenth | R | R lower tenth | Probe | Delivery counts | Eligible |
|---|---:|---:|---:|---:|---:|---|---|
| regular-margin | 86.36 | 83.82 | 86.60 | 84.28 | 79.67 | 504 / 96 / 408 | No |
| regular-behavior | 84.92 | 83.97 | 87.25 | 84.97 | 78.37 | 516 / 80 / 412 | No |
| regular-native | 84.74 | 83.82 | 87.58 | 85.52 | 79.02 | 556 / 48 / 404 | No |
| regular-breadth | 84.38 | 84.34 | 85.62 | 84.64 | 74.92 | 378 / 115 / 515 | No |
| width-margin | 84.72 | 82.19 | 85.62 | 84.61 | 78.36 | 504 / 96 / 408 | No |
| width-behavior | 82.05 | 82.05 | 86.93 | 84.87 | 78.36 | 516 / 80 / 412 | No |
| width-native | 84.56 | 82.89 | 84.97 | 84.87 | 78.20 | 556 / 48 / 404 | No |
| width-breadth | 84.56 | 83.45 | 87.25 | 85.92 | 75.90 | 377 / 122 / 509 | No |

The first and second inventories had 1,586 and 1,585 ExtraTrees passes per
1,600 proposed classifications under the regular rules. Seven and fourteen
were weak. Width variants had 1,586 passes each, with eight and fourteen weak.
The three regular challengers retained 13 and 10 hard regressions. See the
[first](37010/stats.json) and [second](37030/stats.json) counts and the
adjacent family, shape and operation breakdowns. No learner ran.

## Open datasets

Mean counts per matched sample. Metadata support requires five examples
in the same bin. Feature matches use 14 classification and three regression
tables with locally available rows. The metadata panels overlap. No external
scores enter selection.

| Policy | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| reference | 222.00 / 75.00 | 41.00 | 30.00 / 20.00 | 29.00 / 11.00 | 8.05 / 1.21 |
| regular-margin | 271.82 / 76.66 | 46.47 | 36.80 / 20.00 | 29.00 / 11.00 | 8.95 / 0.97 |
| regular-behavior | 269.88 / 77.29 | 46.17 | 36.59 / 20.00 | 29.00 / 11.00 | 8.80 / 0.98 |
| regular-native | 270.60 / 77.29 | 46.30 | 36.12 / 20.00 | 29.00 / 11.00 | 8.71 / 0.97 |
| regular-breadth | 272.20 / 80.44 | 46.51 | 37.51 / 22.16 | 29.00 / 11.00 | 8.87 / 1.22 |
| width-margin | 329.62 / 97.00 | 64.51 | 53.88 / 25.00 | 29.00 / 13.00 | 8.74 / 1.07 |
| width-behavior | 326.16 / 97.00 | 64.07 | 53.41 / 25.00 | 29.00 / 13.00 | 8.71 / 1.07 |
| width-native | 325.95 / 97.00 | 63.99 | 52.12 / 25.00 | 29.00 / 13.00 | 8.24 / 1.16 |
| width-breadth | 330.49 / 97.00 | 64.67 | 54.47 / 26.25 | 29.00 / 13.00 | 8.80 / 1.25 |

The [original TabArena bins](tabarena.csv) combine all widths above 64.
This made the 81- and 1,024-predictor regression datasets look equally
well covered. With [the refined bins](tabarena-refined.csv), both lose
five-example support. The maximum requested width was 256. At most four
wide regressions in each individual requested width survived delivery.
The apparent regression gain on TabArena therefore depends on binning.

| Refined width check | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| width-margin | 287.47 / 84.00 | 52.85 | 42.38 / 21.00 | 29.00 / 11.00 | 8.74 / 1.07 |
| width-behavior | 284.01 / 84.00 | 52.41 | 41.91 / 21.00 | 29.00 / 11.00 | 8.71 / 1.07 |
| width-native | 283.80 / 84.00 | 52.33 | 40.62 / 21.00 | 29.00 / 11.00 | 8.24 / 1.16 |
| width-breadth | 288.34 / 84.00 | 53.01 | 42.98 / 22.25 | 29.00 / 11.00 | 8.80 / 1.25 |

The regular scores are unchanged. Width Breadth retains gains over the
reference on OpenML and CC18. Classification support on TabArena stays
at 29 of 38. Metadata matches alone cannot clear the real-data gate.

## What the smaller families add

Across four fresh panels and 20 draws per panel, the factor family occupies
1.81% of regular Margin classification samples and uniquely covers 0.64%
of reference points. Periodic occupies 2.48% of regression samples and
uniquely covers 1.37% of reference points. Each of the six non-graph
families contributes exclusive support. These are fixed-sample diagnostics.
The candidate shares upstream inputs across response families, so counting
seven families does not establish seven independent input generators.

## Search coverage

The [development manifest](manifest.json) covers 90,972 allocations on
14 panels. Of the 774 passing synthetic coverage, 168 were nondominated
on mean external scores and [38 on worst-panel scores](floor-frontier.csv).
The two frontier implementations produced byte-identical full leaderboards.
Independent scalar selection reproduced every nomination on every panel.

The subsequent width search crossed three allocations with nine narrow
budgets and eleven wide budgets on eight reused panels. None of the 297
settings passed. The best minimum classification coverage was 84.47%
with three narrow slots and zero wide slots under Margin. Keep the 139
mean and 42 worst-panel frontier rows as exploratory evidence.

Production remains on hold for reference fidelity, generator speed, stable
coverage, transfer and training integration. The A100 configuration and
sustained recovery evidence remain open in #352.
