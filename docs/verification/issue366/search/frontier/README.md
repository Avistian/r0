# Which mixtures cover more open datasets?

> **Follow-up** The [inventory search](../selection/README.md) adds 110 settings with a separate proposal budget.

**Hold training.** Of 12,881 settings, 1,380 passed the primary synthetic
checks on the first four panels. Zero passed all six. Keep the
[seven-family fallback](../robust/best.json) and all [eight tied
challengers](challenge.json). Both groups passed seven of eight panels
after two additional comparisons. Neither group qualifies for production.

[Reproduction and recipe codes](run.md) · [Four panels](manifest-4.json) ·
[Six panels](manifest-6.json) · [Validation](verified.json) ·
[Storage](../difficulty/storage.md) · [Capacity design](../robust/capacity.json)

## Where coverage improves

Mean hits over six panels and 100 matched permutations per panel.
Each maximum is independent. A single recipe cannot claim all maxima.

| Source | Available | Native | Fallback | Maximum | Example attaining maximum |
|---|---:|---:|---:|---:|---|
| OpenML classification | 394 | 222 | 223.40 | 273.71 | difficulty/2222220 |
| CC18 classification | 72 | 41 | 41.14 | 46.64 | difficulty/2222220 |
| BeyondArena classification | 98 | 30 | 30.07 | 37.54 | difficulty/2222220 |
| TabArena classification | 38 | 29 | 29 | 29.12 | visible/40022 |
| Local classification rows | 14 | 8.48 | 9.01 | 9.21 | plus6/2201212 |
| OpenML regression | 103 | 75 | 75 | 80.34 | visible/13553 |
| BeyondArena regression | 44 | 20 | 20 | 21.25 | features |
| TabArena regression | 13 | 11 | 11 | 11 | all settings |
| Local regression rows | 3 | 1.24 | 0.96 | 1.24 | native alone |

The sources overlap. CC18 is part of OpenML. Only the local rows use
actual feature samples. The other seven dimensions count metadata
profiles with at least five accepted examples in the corresponding
cell. [Source definitions](../robust/README.md) include width and
missingness, or width and class count for TabArena. The classification
metadata leader passes only two synthetic panels. Native still leads
on real regression rows. Three tables give limited evidence.

## Saved Pareto frontiers

A setting stays if no other eligible setting is at least as good on
every selected dimension and strictly better on one. Keep exact ties.
Compute membership on integer hit totals before formatting. Floor uses
the minimum panel mean independently for each dimension. Passing compares
means within the set clearing every primary synthetic panel in the window.

| Dimensions | Four mean / floor / passing | Six mean / floor / passing |
|---|---:|---:|
| All nine | 55 / 129 / 65 | 126 / 123 / 0 |
| Metadata | 16 / 79 / 50 | 28 / 76 / 0 |
| Real rows | 28 / 55 / 18 | 55 / 54 / 0 |
| Classification | 29 / 117 / 65 | 32 / 70 / 0 |
| Regression | 125 / 1,226 / 72 | 68 / 1,585 / 0 |

Open the CSV parts below. The final five flags identify membership.
The floor files here retain membership only. The offline explorer
includes full means, floors and flags for every setting. The manifests
pin the complete tables and all 30 CSV exports, including empty sets.

- Six means [1](front-6-1.csv) [2](front-6-2.csv) [3](front-6-3.csv)
- Six floors [1](floor_front-6-1.csv) [2](floor_front-6-2.csv) [3](floor_front-6-3.csv) [4](floor_front-6-4.csv) [5](floor_front-6-5.csv)
- Four means [1](front-4-1.csv) [2](front-4-2.csv)
- Four floors [1](floor_front-4-1.csv) [2](floor_front-4-2.csv) [3](floor_front-4-3.csv) [4](floor_front-4-4.csv)
- Four passing [1](passing_front-4-1.csv) [2](passing_front-4-2.csv)

## Synthetic selection and repeats

The search covers all 7,776 combinations of six column policies across
five families, 2,186 other difficulty settings, 2,915 other response and
catalogue settings, two crossed controls, one task split and native.
Settings reuse draws and can agree on outcomes. The earlier 21,022
proposals lack comparable panel records and stay in the
[weight search](../weighted/README.md).

Each panel proposes 800 classification and 400 regression tasks. Require
at least 1,000 deliveries, at least 90% classification ExtraTrees passes,
at most 3% weak classifications before filtering, and at least 85% / 80%
matched classification / regression support after filtering. Lower tenths
over 20 permutations assess sensitivity. These checks omit I2 speed,
effective breadth and external qualification.

The [visible screen](selection.json) kept the fallback. The
[shortlist](repeat-plan.json) included two tied variants, two variants
with more narrow and masked tasks and two uniform controls. All seven
fell below 85% on the classification lower tenth on 36770.
[Replay](replay.json) matched 2,853 distinct identities.

Next, rank the complete six-panel population by worst primary margin,
then worst lower-tenth coverage margin. Normalize delivery surplus by
1,200. Use synthetic data alone. The eight leaders improve the minimum
classification coverage from 84.48% to 84.84% on 36730. Their worst
lower-tenth margin is −2.02 percentage points. The two newer panels
were already inspected for the visible search, so the response comparison
is exploratory. Use new addresses for a final decision.

| Panel | Fallback classification / regression | Eight leaders classification / regression |
|---|---:|---:|
| [36770](challenge-36770.json) | 85.56 / 85.99 | 86.80 / 85.99 |
| [36780](challenge-36780.json) | 86.76 / 89.49 | 87.13 / 88.22–88.85 |

The [36770](36770.json) and [36780](36780.json) fallback delivered
1,147 and 1,150 tasks. Its local classification hits beat native on
[36770](real-36770.json) and trailed on [36780](real-36780.json).
Regression trailed both times. The separate metadata audits cover
[OpenML and BeyondArena](open-36770.json) [again](open-36780.json)
and [TabArena](arena-36770.json) [again](arena-36780.json).
No external hit count enters selection. Prioritize a wider distribution
of input shapes and real regression support in the next independent
audit. Reconstructed I2 remains above 0.75 seconds. The A100 supply
measurements used an earlier workload.
