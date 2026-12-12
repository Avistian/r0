# Which mixture survives a change of panel?

> **Follow-up** The [difficulty search](../difficulty/README.md) keeps this fallback and adds two confirmations and a compact storage audit.

**Keep the seven-family `none/2212110` fallback. Hold #367.** On the
fourth panel it beat the task-specific challenger on both primary support
measures. Classification had fallen to 84.48% on the previous panel.
Regression stayed above 80% throughout. Neither the real-data advantage
nor the reconstructed I2 speed target has been demonstrated.

[Final decision](decision.json) · [Recipe](best.json) + [base](../weighted/incumbent.json) ·
[Search protocol](run.md) · [Replay](replay.json) · [Production design](capacity.json)

The [earlier search](../weighted/README.md) explored all 48 families and
21,022 distinct proposals. This round holds the base weights fixed and
varies the response law, missingness and catalogue substitutions. The core
is 52% graph-augmented. It retains native regression and changes classification
targets. Seven families won this comparison of 7, 11 and 13 families.
No claim follows about the best family count at other weights or shapes.

## How the winner changed

1. On [36710](36710.json) and [36720](36720.json), 624 of
   [2,916 distinct settings](frozen.json) cleared the four synthetic
   screening margins. The winner's classification lower tenths were 85.44%
   and 86.51%. All seven slots have fixed weights. Real data has no vote.
2. On [36730](36730.json) the prior balanced6 had stronger primary
   classification coverage, but its lower tenth was 81.41% against 82.27%
   for the winner. The preselected minimum-margin rule kept the winner.
   Both estimates warn against relying on a single subsample.
3. Reopening these three panels for [task-specific selection](tasks.json)
   left zero recipes meeting all classification margins across the three
   and all 2,916 meeting regression coverage. Freeze balanced6/2201210 for
   classification and plus6/0011112 for regression. The resulting split
   lost to the seven-family fallback on the fresh [36740](tasks-test.json).
   No other challenger was eligible for promotion in this round.

Each recipe requests 1,200 draws per panel, 800 classification and 400
regression. ET passes and weak GBDT scores below .02 use the scored
classification denominator before filtering. Primary coverage uses seed
366 after filtering. Lower tenth uses 20 matched subsamples. Worker seconds
include rejected generation and postprocessing, excluding audit probes.
Shared measurements are reused across variants. Timings reflect local
contention and cannot establish sustained supply. The plus6 substitutions
on 36730 include a resource refusal and an observation overflow. Both
remain in attempts.

## Fourth panel · 36740

| Recipe | Delivered | Clf / reg % | Lower tenth % | ET passes | Weak | Seconds per delivery |
|---|---:|---:|---:|---:|---:|---:|
| native | 868 | 86.27 / 92.60 | 85.34 / 92.28 | 551/800 | 217 | 0.365 |
| none/2212110 | 1148 | 87.38 / 88.42 | 86.25 / 86.82 | 799/800 | 5 | 0.267 |
| balanced6/0000000 | 1124 | 85.16 / 85.53 | 83.28 / 83.92 | 782/798 | 10 | 0.366 |
| balanced6/2201210 | 1127 | 86.64 / 86.17 | 84.58 / 84.86 | 785/798 | 13 | 0.365 |
| plus6/0011112 | 1124 | 85.53 / 86.82 | 84.77 / 85.82 | 783/799 | 7 | 0.393 |
| split | 1126 | 86.64 / 86.82 | 84.58 / 85.82 | 785/798 | 13 | 0.366 |

## First confirmation · 36730

| Recipe | Delivered | Clf / reg % | Lower tenth % | ET passes | Weak | Seconds per delivery |
|---|---:|---:|---:|---:|---:|---:|
| native | 885 | 87.36 / 84.24 | 87.00 / 85.50 | 557/800 | 198 | 0.419 |
| none/0000000 | 1148 | 82.13 / 85.53 | 82.11 / 84.24 | 797/800 | 0 | 0.297 |
| plus6/0000000 | 1131 | 85.20 / 85.85 | 81.75 / 84.86 | 785/799 | 9 | 0.474 |
| balanced6/0000000 | 1130 | 85.74 / 84.89 | 81.41 / 83.25 | 785/800 | 9 | 0.429 |
| none/0111110 | 1148 | 83.03 / 86.82 | 82.80 / 85.47 | 797/800 | 0 | 0.297 |
| none/2222222 | 1147 | 84.12 / 86.82 | 81.91 / 85.50 | 796/800 | 9 | 0.296 |
| none/2212110 | 1146 | 84.48 / 86.82 | 82.27 / 85.47 | 795/800 | 9 | 0.296 |
| plus6/0212210 | 1131 | 84.66 / 86.82 | 81.91 / 85.82 | 785/799 | 10 | 0.473 |
| balanced6/0212110 | 1129 | 85.74 / 85.85 | 82.11 / 83.92 | 784/800 | 10 | 0.429 |

## External diagnostics on 36740

| Recipe | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | TabArena distance | Local rows 14 / 3 |
|---|---:|---:|---:|---:|---:|---:|
| native | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 0.726 / 0.514 | 7.92 / 1.60 |
| none/2212110 | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 0.789 / 0.519 | 9.00 / 1.31 |
| balanced6/0000000 | 223.4 / 75.0 | 41.2 | 30.6 / 20.0 | 29.0 / 11.0 | 0.782 / 0.515 | 8.94 / 1.30 |
| balanced6/2201210 | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 0.793 / 0.515 | 9.02 / 1.30 |
| plus6/0011112 | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 0.780 / 0.517 | 8.95 / 1.31 |
| split | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 0.793 / 0.517 | 9.02 / 1.31 |

Read pairs as classification / regression. The first four benchmark
columns count datasets whose descriptor cell has at least five accepted
synthetic examples, averaged over 100 matched permutations. The
[497 OpenML IDs and 142 BeyondArena names](open-split.json) use width
and missing fraction per [this protocol](../weighted/run.md).
CC18 is a tagged subset. Sources can overlap. Do not sum those counts.

[TabArena v0.1](arena-split.json) uses [51 derived descriptors](tabarena.csv)
from [Erickson et al., Table B.2, p. 40](https://arxiv.org/pdf/2506.16791#page=40).
Treat the published column count as including one target. Use predictor
width bins ending at 4, 8, 16, 32, 64 and overflow, crossed with exact
class count or zero for regression. Synthetic classes use observed labels
for response laws and the proposed vocabulary for catalogue draws.
Missingness is unavailable in this table and is excluded. No size match
beyond room for 614 context and 64 query rows is required. The per-ID
mean counts follow the ID arrays in the report.

Every finalist covers 40/51 under this coarse definition. Ten datasets
exceed 64 predictors and ID 46913 has four. Total variation distance
compares frequencies across all cells, lower is closer. The fallback's
classification distance was better than native on [36730](arena.json)
and worse on 36740. Profile coverage cannot establish performance or
feature-level coverage on the TabArena tasks.

Only the [last column](real-36740.json) uses actual cached feature rows.
It reports mean hits across the [17-table audit](../weighted/extra_real.md).
Regression trails native on all four panels. Classification improves on
three, with [36710](real-36710.json) the exception. See also
[36720](real-36720.json) and [36730](real-36730.json). Full CC18 and
TabArena feature audits remain unmeasured.

## What still limits this mix?

* **Diversity and difficulty.** At 36740 the fallback covers 61.50% of
  native classification probe patterns versus 88.50% for native itself.
  Post-filter learnable mass outside the anchor is 16.88% classification
  and 10.93% regression. The 1,148 deliveries occupy 413 structural and
  335 behavior cells. Additive 49203 and graph-augmented 49215 share
  a regression probe cell despite different identities. Hold out entire
  mechanism and shape combinations for transfer checks. The current panels
  vary seeds within the same regimes.
* **Filtering.** [Family counts](families-36740.csv) give 624/1,200 graph
  proposals and (415 + 157)/1,148 = 49.83% delivered. The graph slot
  accounts for all five weak classifications and all 51 regression
  rejections. [Shape counts](shapes-36740.csv) separate the requested
  widths. Two additional catalogue resource refusals on 36740 affect
  challengers, with neither refilled. The next search should test input
  width, categorical balance, missingness and task difficulty together.
  More target variants alone cannot supply absent shapes.
* **Speed and production.** Local upstream timings do not qualify the
  reconstructed I2 path. Its earlier medians of 3.435 s classification
  and 4.243 s regression exceed 0.75 s. [Capacity settings](capacity.json)
  update the recipe for the [existing A100 plan](../weighted/production.md).
  The previous cost and supply examples use earlier workloads. No capacity
  or budget decision follows. A production adapter, verification of
  sustained supply, storage, recovery, actual cost and the 80 GB sweep
  remain open. No learner ran.
