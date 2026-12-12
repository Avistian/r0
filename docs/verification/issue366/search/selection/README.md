# Can we choose a more representative inventory?

**Synthetic coverage passes. Production remains on HOLD.** Keep
[pool/2111112/relative/1008](best.json) as the leading inventory
candidate and [none/2212110](../robust/best.json) as the inexpensive
single-panel fallback. The selected inventory trades generation work for
better coverage. Each pair of comparisons shares **one** delivery.
Across eight comparisons there are four separate inventories, including
one new inventory for confirmation.

[Preparation and disk](storage.md) · [Run locally](run.md) · [110 settings](screen.csv) · [Full leaderboard manifest](manifest-6.json) ·
[Replay](replay.json) · [Open-data checks](verified.json)

## Fresh confirmation

We froze the leader on six synthetic development panels. Two new reference
samples use disjoint addresses. A random control draws the same number
from the same accepted pool. Values below are matched feature coverage
percentages for classification / regression, after filtering. The last
two columns count additional subsamples clearing both coverage limits.
These repeated subsamples are dependent.

| Policy | [36810](36810.json) | [36820](36820.json) | 36810 of 180 | 36820 of 180 |
|---|---:|---:|---:|---:|
| Native | 85.40 / 84.54 | 85.14 / 90.55 | 172 | 175 |
| Existing fallback | 83.76 / 88.49 | 87.05 / 86.65 | 16 | 162 |
| Challenger before selection | 83.76 / 88.16 | 86.67 / 86.97 | 26 | 159 |
| Random 1,008 | 84.49 / 85.53 | 85.52 / 86.97 | 75 | 60 |
| Selected 1,008 | **89.96 / 92.11** | **91.05 / 91.86** | **180** | **180** |

The fresh [raw audit](36810-audit.json) records 1,597/1,600 classification
ExtraTrees passes (99.81%) and 7/1,600 weak classifications (0.44%).
Of 2,400 proposals, 2,305 passed filtering. We selected 672 classification
and 336 regression tables. The other 1,297 accepted tables still cost
compute. Only **42%** of proposals reached the offline inventory. Across
the three development pairs, the lowest classification pass rate was
99.625% and the highest weak share was 0.8125%.

On the [first](36710.json), [second](36720.json), [third](36730.json),
[fourth](36740.json), [fifth](36750.json) and [sixth](36760.json)
development comparisons, worst primary coverage was 88.85% / 89.33%.
The minimum lower tenths were 86.59% / 86.93%. On fresh comparisons
the minimum lower tenths were 86.68% / 89.47%. These use the original
20 permutations. All 1,440 additional matched subsamples passed both
coverage thresholds across the eight comparisons.

## What the selection loses

The graph slot requested 1,248/2,400 proposals (52%). It contributed
520/1,008 deliveries (51.59%). See [family](36810-family.csv) and
[shape](36810-shape.csv) splits. Selection uses context features only.
The fresh structural entropy-effective count fell from 275.55 with
random selection to 250.53. The corresponding behavioral count rose
from 191.64 to 194.19. These are counts of coarse descriptor cells.
They do not measure independent mechanisms or predictive transfer.

Fresh classification probe-pattern coverage averaged 62.58% versus
85.76% for native. A high geometric coverage score can coexist with
a narrower range of prediction tasks. The factor slot in 2111112 uses
a curved response on upstream inputs. It does not retain the original
independent factor feature generator. Neither the seven slot names
nor the 1,008 unique identities establish sufficient diversity.

The fresh audit records 864.66 worker seconds for the raw proposals
including rejected and discarded draws, excluding downstream audit probes.
Times reflect local contention and shared raw inputs. Selection uses
a bounded pool with quadratic pairwise memory. The prior [storage
measurement](../difficulty/storage.md) applies to the single-panel
fallback. Size this new inventory, recheck sustained supply and checkpoint
recovery and repeat capacity measurements before making a #352 decision.
Reconstructed I2 remains above 0.75 seconds.

## Open data and Pareto frontiers

The [earlier 12,881 settings](../frontier/README.md) remain available.
Adding 110 pooled schedules gives **12,991 settings**. Ten clear the
primary synthetic checks on all six development comparisons. Two also
clear the lower tenths throughout. The synthetic leader is dominated on
open-data means by the pooled fallback. No real data entered selection.

| Mean hits | Native | Selected | Pooled fallback |
|---|---:|---:|---:|
| Development classification rows of 14 | 8.48 | 9.04 | 9.24 |
| Development regression rows of 3 | 1.24 | 0.91 | 0.99 |
| [36810](36810-rows.json) classification / regression | 6.27 / 1.21 | 7.79 / 1.03 | unmeasured |
| [36820](36820-rows.json) classification / regression | 6.67 / 1.03 | 8.84 / 1.44 | unmeasured |

The selected policy ties native on development OpenML and CC18 metadata.
TabArena classification averages 28.997 versus 29. Regression ties at
11. Compare [fresh metadata](36810-open.json) and [TabArena](36810-arena.json)
with [the second reference](36820-open.json) and [its TabArena audit](36820-arena.json).
The strict real-data gate remains open. Only 17 local tables have row
samples. The hundreds of metadata records include overlapping sources.

[Four-panel manifest](manifest-4.json) and [six-panel manifest](manifest-6.json)
pin all 30 views. The six-panel all-measure mean frontier retains 140
recipes. Among primary passers, inspect [all nine](passing_all-6.csv),
[rows](passing_rows-6.csv), [metadata](passing_metadata-6.csv),
[classification](passing_classification-6.csv) and [regression](passing_regression-6.csv).
The front CSV parts in this directory retain union membership with five
flags per row. Floor parts store membership only. The offline explorer
retains every value and failed recipe. Pooled recipes share candidate
inventories within panel pairs and use twice the proposal budget.
