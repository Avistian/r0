# CPU challenger board for #366

> **[Revised split and nine-wide both passed the 32-reference CPU screen](strata/paired-results/README.md)**. Candidate 6 retains more probe diversity at twice the draw budget.

> **Regular-width results** [Candidate 6 and all fresh metrics](numeric/README.md) lead the regular-width comparison. Review [delivery quotas and TabArena width sensitivity](balance/README.md), [batch compatibility](balance/batching.md) and [the regression leader](effective/README.md). Production remains on hold.
>
> Earlier rounds include [breadth](breadth/README.md) and [the four-panel search](robust/README.md). The results below are historical.

> **Subsequent round** The [full catalogue comparison](catalog/README.md) retains the original seven-family incumbent and adds a 13-family fallback. Results below belong to the earlier panel.

**The initial fallback was narrow/diverse.** Its [frozen recipe](current/best.json)
and [standings](current/standings.json) retain the decision if no challenger clears
all gates. Production eligibility remains **HOLD**. No learner ran in this search.

| Frozen challenger on the common validation panel | Delivered / 1,200 | Clf coverage | Reg coverage | ET pass / 800 | Weak / 800 | CC18 / 9 |
|---|---:|---:|---:|---:|---:|---:|
| [Narrow diverse](narrow/diverse.json) | 1,147 | 88.15% | 87.46% | 797 | 0 | 6 |
| [First diverse](repeat/diverse.json) | 1,139 | 85.37% | 86.44% | 797 | 0 | 6 |
| [Narrow compact](narrow/compact.json) | 1,182 | 84.63% | 87.46% | 799 | 0 | 7 |
| [First compact](repeat/compact.json) | 1,199 | 82.96% | 86.78% | 799 | 0 | 7 |
| Independent native reference | 884 | 88.15% | 92.20% | 570 | 194 | 4 |
| Same-address native reference | 846 | 88.33% | 89.49% | 551 | 213 | 7 |

Each profile scored 1,200 tables. The requested minimum was 1,000. The primary
comparison uses [the original metric](../README.md) with 540 accepted
classification and 295 accepted regression tables per profile, seed 366.
Coverage floors are 85% and 80%, ET ≥90% and weak ≤3% before filtering.
All finalists use the same test addresses and matched native source hashes.
The [leader replay](current/replay.json) verified every identity and decision from
saved raw inputs. The prior [incumbent](history/standings.json) remains visible.

## What changed

The leader assigns 52% to an augmented graph response, 22% to soft routing,
9% to additive, 6% to partition, 5% to quadratic, 4% to periodic and 2% to the
independent factor model. Filtering changes the graph share to 571/1,147.
The graph branch preserves native regression. Classification combines a random
effect for the native label with a sparse response from four observed coordinates
and noise. Other branches replace the response with authored functions. All
except the factor branch use the graph covariates. Thus 98% of feature tables
originate in the graph bank. The response families share a sparse additive
backbone and context quantiles make labels more balanced. This is a material
departure from native tasks. The design may favor shortcuts and does not
demonstrate transfer to real data, equivalence to the whole r0 portfolio or
upstream distributional parity.

Across 800 classification pairs, 760 retained identical feature descriptors.
The leader gained 249 ET passes and lost three. All 213 previously weak
classification cases crossed .02. Two exceeded .98. There were 57 hard
regressions below .15. Outside-learnable mass reached 18.70% for classification
and 14.24% for regression. The unchanged native reference and earlier failed
[48-family comparison](../summary.json) remain separate controls.

## Scope of the real-data claim

The leader hit six of nine cached CC18 feature panels. Adult, kc1 and
blood-transfusion-service-center missed. A [post-selection sensitivity check](current/sensitivity.json)
repeated the matched subsampling with seeds 366–465 on the same tables.
For the leader, 5th/median/95th percentiles were 84.6/86.3/87.8% classification
and 83.0/85.1/87.1% regression. It averaged 5.40 hits vs 4.87 independent
native, 6.96 paired native and 6.32 narrow compact. It beat independent native
on 57 of 100 resamples. These are sensitivity summaries, not independent
replications. None of the three missed datasets were hit in any resample by
the leader. Full CC18, TabArena and real regression remain unmeasured.
Do not optimize against these nine datasets.

The reconstructed I2 median remains [4.243 seconds](../summary.json) vs ≤0.75
seconds. The faster external bank used here cannot qualify that path. The earlier
source and composition limits remain. Use #367 to test predictive value with
the paired native reference and retain a hard-regression and shortcut audit.

## How to maintain the challenger

1. Preserve every frozen candidate, including rejected rounds. On a new common
   panel rerun the incumbent and challengers before replacement. Recompute
   standings with leaderboard.py. It refuses incompatible panel hashes or limits,
   duplicate plans, changed plan files and incomplete scored volume.
2. Rank by the worst signed margin across the two support floors, ET and weak
   gates. Break ties by summed shortfalls, minimum support margin, outside-learnable
   mass, lower worker time per delivery and recipe hash. Real hits never rank
   candidates. Use the best available recipe as the fallback even on HOLD.
3. Save a new board, preserve the old one and replay the winner. The local
   fallback decision does not change protected model results or authorize spend.

[Search and reproduction](run.md) · [First validation](first/result.json) ·
[Common panel, previous recipes](repeat/result.json) · [Common panel, narrowed recipes](narrow/result.json)

## Do the prediction problems look similar?

Only partly. [Exploratory probe coverage](current/behavior.json) compares the
joint pattern of GBDT, trees, ridge and nearest-neighbor query lifts. Median
coverage of native classification and regression patterns was 54.1% and 79.7%
for the leader, compared with 87.3% and 86.1% for the independent native sample.
Augmenting the eight input descriptors with all four lifts gave 68.1% and 83.1%
for the leader. A high feature match can hide a change in prediction difficulty.

The diagnostic clips lifts to ±1 for distances, uses the same local third-neighbor
radius with a .01 minimum scale for each lift, and reports medians over matched
subsamples using seeds 366–385. The four raw median scores in the file follow
the probe order above. The linear_close field counts ridge within .05 of GBDT
or better. The anchor self-match is a sanity check. This analysis was added
after ranking and did not influence the shortlist. Preserve the native reference
and test for reliance on the shared sparse response before scaling.
