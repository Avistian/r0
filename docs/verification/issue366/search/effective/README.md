# Which tasks should survive inventory selection?

**Use the Useful allocation as the regression research leader. Keep production on hold.**
It keeps Breadth classification, changes regression responses and fixes seven
regression family counts. On two new inventories, near-duplicate regression
pairs fell by 35% and 41%. On average, 34.5 more of the 336 regressions fell
in the learnable range. The cost was five OpenML regression profiles.

[Decision](decision.json) · [Frozen choices](choices.json) · [Development search](ranking.json) ·
[How to reproduce](run.md) · [Preparation and storage](storage.md)

## Four disjoint references on two new inventories

Each inventory uses 2,400 proposals, including all refusals. Select 672
classification and 336 regression tasks. Each pair of references shares a
delivery. The table shows minima across four panels, with a second minimum
over within-panel tenth percentiles. All four policies share the identical
classification delivery. Its worst primary coverage was 87.39% and worst
lower tenth 85.60%. At least 1,587 of 1,600 proposed classifications passed
ExtraTrees and at most 11 were weak.

| Regression policy | Primary % | Lower tenth % | Mean probe support % | Near pairs across the two inventories | GBDT in range | Hard |
|---|---:|---:|---:|---:|---:|---:|
| Breadth | 86.77 | 85.16 | 79.66 | 2,395 / 2,006 | 251 / 260 | 9 / 7 |
| Sparse | 89.68 | 88.97 | 80.07 | 1,657 / 1,301 | 286 / 293 | 9 / 9 |
| Support | 89.35 | 88.39 | 83.48 | 1,806 / 1,650 | 274 / 272 | 12 / 9 |
| Useful | 87.78 | 87.78 | 81.19 | 1,552 / 1,183 | 285 / 295 | 8 / 6 |

The [first](36910/stats.json) and [second](36930/stats.json) inventories
each contain 56,280 unordered regression pairs. A near pair differs by
at most 0.05 on each of four probe improvements clipped to [-1, 1].
The probes are GBDT, ExtraTrees, ridge and nearest neighbors. Hard means
GBDT improvement below 0.15. In range means 0.02 to 0.98 inclusive. These
conditions can overlap. The probe scores are used to compare completed
recipes and never to select a particular address for delivery.

The new screening grid crossed five feature policies, five noise rates,
three neighborhood sizes and [128 family quotas](quotas.csv) plus the
unconstrained control, giving 9,675 settings. All cleared regression coverage
on the six reused development panels. 3,504 also reduced near pairs on
every inventory, kept average probe support, retained hard tasks and
preserved the minimum in-range count. Sparse minimized mean near pairs,
Support maximized minimum probe support, Useful maximized minimum in-range
count. Quota 49 is zero-based. It delivers 170 graph, 13 additive, 16
quadratic, 27 periodic, 85 soft-routing, 18 partition and 7 factor tasks.
Within families the feature selector preserves the global relative ranking.
The [fresh rule](choices.json) favored the lowest worst paired ratio.
Sparse remains the option with the highest minimum regression coverage.

## Public coverage

The [regression frontier](external-frontier.csv) retains 49 eligible settings.
[Four frontiers](allocations.json) cover mean and worst-panel performance.
Here are fresh means over four references, each with 100 matched subsamples.
The counts overlap. Metadata checks require at least five matches in a
descriptor cell. Only the last column uses sampled real features.

| Policy | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| Breadth | 281.46 / 80 | 47.90 | 41.99 / 21.47 | 29.33 / 11 | 8.85 / 0.58 |
| Sparse | 281.46 / 75 | 47.90 | 41.99 / 20 | 29.33 / 11 | 8.85 / 1.04 |
| Support | 281.46 / 79.49 | 47.90 | 41.99 / 20 | 29.33 / 11 | 8.85 / 1.03 |
| Useful | 281.46 / 75 | 47.90 | 41.99 / 20 | 29.33 / 11 | 8.85 / 1.03 |
| Incumbent | 222 / 75 | 41 | 30 / 20 | 29.00 / 11 | 8.91 / 1.01 |
| Adaptive width + incumbent | 320 / 97 | 63 | 49 / 25 | 28.99 / 13 | 9.03 / 1.03 |
| Adaptive width + Breadth | 339.96 / 97 | 65.92 | 58.63 / 25.82 | 29.31 / 13 | 8.74 / 0.99 |

Native averaged 8.39 / 0.68 on real rows. This sample is too small to
establish generalization. The adaptive width rows are exploratory. Keep
the unchanged-source and real-feature gates open.

## Width refusal

The [fixed plan](width-settings.json) requested 24 narrow and 30 wide
deliveries in each inventory. The first inventory supported them. In
the second, narrow regression addresses 88248 and 88284 were unpredictable
and 88260 had a constant target. Only seven of ten were available for eight
slots. **The fixed policy failed.** Keep these draws and charge them.

The [adaptive budget](width/36930/budget.json) uses 21 narrow, 30 wide
and 957 regular slots in that inventory, preserving two classifications
per regression. It fits no replacements outside the original proposals.
The incumbent variant cleared primary and lower-tenth checks at 87.16% /
87.46% and 86.77% / 87.00% respectively. Width + Breadth missed the
classification lower tenth at 84.11%. The adjustment was made after
seeing the shortage. Require an independent replay before promotion.
Widths above 64 remain outside the production interface. A coarse
over-64 bin cannot establish equivalence to thousand-column datasets.

[Effective breadth, reservations and unchanged-source stress tests](diversity.md)
