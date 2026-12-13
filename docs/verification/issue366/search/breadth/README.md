# Breadth wins the synthetic comparison

**Keep Breadth as the CPU research leader. Production remains on hold.**
The incumbent stays available for synthetic margin, Behavior for probe support
and Volume for delivery count. The [width follow-up](width.md) is exploratory.

## Four fresh panels, two new inventories

The [decision](decision.json) uses the [rule](rule.json) recorded before
fresh scoring. For a replacement, every panel must meet both primary and
lower-tenth coverage of 85% / 80%, with at least 1,000 deliveries per
inventory, classification ET at least 90% and weak draws at most 3%.
Require mean classification probe support to rise at least five points and
regression to lose at most three. Prefer delivery count, then worst margin,
then classification gain. External datasets do not enter that decision.

| Plan | Worst coverage % | Worst lower tenth % | Mean probe change (points) | Extra resamples passing |
|---|---:|---:|---:|---:|
| Incumbent | 89.71 / 87.86 | 88.50 / 86.20 | baseline | 720/720 |
| Behavior | 87.04 / 87.86 | 86.65 / 86.20 | +16.56 / +2.66 | 720/720 |
| Volume | 86.11 / 84.66 | 84.44 / 84.63 | +17.81 / +3.01 | 683/720 |
| Breadth | 87.96 / 88.06 | 86.83 / 86.17 | +17.88 / +0.80 | 720/720 |

Volume misses classification stability. Breadth beats Behavior by 0.19
percentage points of worst margin. Resamples reuse tables and do not give
720 independent experiments. Inspect [inventory one](audit/36840) and
[inventory two](audit/36860) for family, operation and shape counts.

| Fresh means | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| Incumbent | 222 / 75 | 41 | 30 / 20 | 28.97 / 11 | 8.95 / 0.61 |
| Behavior | 230.81 / 75 | 42.26 | 34 / 20 | 29 / 11 | 8.83 / 0.61 |
| Volume | 262 / 75 | 45 | 32 / 20 | 29.05 / 11 | 8.99 / 0.57 |
| Breadth | 271.06 / 80.40 | 46.29 | 36.18 / 21.59 | 29 / 11 | 8.75 / 0.57 |

Native averages 8.61 / 0.83 on the local tables. The weakness on regression
rows remains. Three regression tables cannot support a broad transfer claim.
Keep source parity, whole-mechanism holdouts, reconstructed I2 speed, training
integration and sustained GPU supply, recovery and cost as separate gates.

[Reproduction](run.md) · [Settings](corrected.json) · [Decision rule](rule.json) ·
[All coverage dimensions](manifest-6.json) · [Verification](verified.json)

## Six development references

Three independent 2,400-proposal inventories each share two references.
The same address is reused across challengers. Classification and regression
appear in that order. Synthetic coverage is the minimum across references.
ET is the lowest classification pass rate and weak is the highest fraction
with GBDT improvement below 0.02. Each is measured before selection.

| Plan | Delivered | Coverage % | ET % | Weak % | Min classification probe coverage % |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,008 | 88.85 / 89.33 | 99.625 | 0.8125 | 58.30 |
| Behavior | 1,008 | 85.56 / 89.33 | 99.50 | 0.75 | 80.42 |
| Volume | 1,296 | 85.92 / 86.67 | 99.625 | 0.75 | 78.60 |
| Breadth | 1,008 | 85.38 / 87.33 | 99.50 | 0.75 | 79.06 |

The incumbent has the largest margin. Behavior maximizes the smaller of the
two worst paired probe gains. Volume prioritizes the largest eligible inventory.
Breadth also requires at least five narrow and five masked deliveries for
each task on each inventory. These are descriptive probes of fitted models.
A higher score means a wider match to reference behavior.

### Open data

Each entry is a mean count over six panels with 100 matched subsamples per
panel. Columns overlap. Only the last column uses actual sampled rows.
The metadata checks require at least five synthetic matches to a profile.
TabArena uses predictor-width bins and exact class count. Other metadata
panels use predictor-width and missingness bins. None measure learner performance.

| Plan | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| Native reference | 222 / 75 | 41 | 30 / 20 | 29 / 11 | 8.48 / 1.24 |
| Earlier fallback | 223.40 / 75 | 41.14 | 30.07 / 20 | 29 / 11 | 9.01 / 0.96 |
| Incumbent | 222 / 75 | 41 | 30 / 20 | 28.997 / 11 | 9.04 / 0.91 |
| Behavior | 237.63 / 75 | 43.35 | 37.32 / 20 | 29 / 11 | 8.83 / 0.91 |
| Volume | 262 / 75 | 45 | 32 / 20 | 29.05 / 11 | 9.16 / 0.95 |
| Breadth | 277.44 / 80.25 | 47.33 | 39.13 / 21.74 | 29 / 11 | 8.95 / 0.86 |

The [TabArena file](tabarena-51.csv) counts successes out of 600 per ID.
All plans miss eight classification and two regression datasets above 64
predictors. Volume reaches four-predictor ID 46913 in 32 samples and misses
ID 46906 twice. The six [leading classification settings](tabarena-leaders.csv)
each tie across 75 regression choices for 29.1283 / 11. All 120,989 recipes
match 11 regression profiles. Metadata was inspected after synthetic selection.
Do not optimize the frozen confirmation on these results.

### How much of the space was searched?

The [seven mechanisms](../weighted/incumbent.json) keep their proposal weights.
For graph classification, fit a context-only ExtraTrees model to 410 rows
and measure prediction error against the majority predictor on the remaining
204 context rows. Keep the original response above the chosen threshold.
Otherwise use the curved response. Cross eight thresholds, five feature
policies, two classification and five regression noise policies, three
neighborhood sizes and six delivery sizes. No query labels drive routing.
The relative selector uses accepted context features only.

1,440 classification and 450 regression settings yield 108,000 equal-size
pairs. Two overlap prior recipes. Of the 108,000, 31,800 clear both primary
and lower-tenth synthetic screens, including 195 meeting the extra breadth
requirement. These combinations reuse generated tables.

The expanded board has 120,989 named settings with 58,208 passing all six
primary comparisons. The [nine-dimensional frontier](all-1.csv) has 1,201
settings in numbered chunks 1–12. The [passing subset frontier](passing_all-1.csv)
has 715 in chunks 1–7. See also [metadata](passing_metadata-1.csv) and
[local rows](passing_rows-1.csv). The offline explorer includes every name,
the minimum across panels and both four- and six-panel comparisons.
