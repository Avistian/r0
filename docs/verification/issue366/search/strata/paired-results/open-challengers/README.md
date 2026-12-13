# Open-data challengers for learner comparison

Keep **Breadth** for #367 alongside the revised split and nine-wide.
Breadth had the highest average OpenML and BeyondArena support on both
tasks. It tied Sparse, Support and Useful on classification because
all four use the same classification delivery. Useful adds a regression
contrast with 4,607 useful regression deliveries versus 4,119 for
Breadth. Useful here means a GBDT score from 0.02 to 0.98 inclusive.
Mix-7 led local classification. The incumbent led local
regression and all four minimum synthetic coverage measures.

| Policy | Synthetic passes / 32 | OpenML clf / 394 | OpenML reg / 103 | TabArena clf / 38 | Local clf / 17 | Local reg / 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Revised split | 32 | 230.40 | 75.00 | 31.269 | 10.864 | 1.102 |
| Nine-wide | 32 | 230.47 | 75.00 | 31.270 | 10.861 | 1.073 |
| Breadth | 29 | 277.44 | 80.05 | 29.013 | 11.251 | 0.979 |
| Useful | 29 | 277.44 | 75.00 | 29.013 | 11.251 | 1.077 |
| Mix-6 | 28 | 276.37 | 78.13 | 29.014 | 11.336 | 0.934 |
| Mix-7 | 29 | 276.30 | 78.13 | 29.012 | 11.372 | 0.934 |
| Incumbent | 32 | 223.04 | 75.00 | 28.977 | 11.342 | 1.113 |
| Native | 29 | 222.00 | 75.00 | 29.000 | 10.577 | 0.890 |

The [full comparison](summary.csv) retains all 20 profiles. All tied at
11 of 13 on TabArena regression. The [762 catalog memberships](catalog/)
give supported subsamples out of 3,200 for every profile. These are
dependent observations on fixed datasets. Small numerical differences
such as the 0.00094 gap between nine-wide and the revision on TabArena
classification have no demonstrated predictive significance.

All 17 older challengers need **2,400 proposals** per inventory and
miss the wide-table requirement. Breadth missed synthetic classification
on three references and changed the mechanism shares. These challengers
remain exploratory. Use equal learner training budgets in #367 and
account separately for the extra preparation work. The upstream native
control uses its own acceptance filter. This retrospective replay reused
the same extension references and did not reopen selection for #366.

## How to read the comparison

Each of 16 extension inventories (48–63) has two synthetic references.
Use inventories as the units of comparison. For each policy the
[summary](summary.csv) shows minimum synthetic coverage and minimum
within-reference tenth percentile (20 matched subsamples), with means
for the remaining measures. The [misses](misses.csv) identify each
reference below 0.85 classification or 0.80 regression, applying both
limits to the primary measurement and q10. The [inventory checks](checks.csv)
also show failures on proposal budget, minimum shape exposure, exact
504/96/408 mechanism counts, worst ExtraTrees and weak rates over
**all** classification proposals, maximum upstream median time and
mean differences versus native. Classification, CC18 and combined
TabArena require positive differences. Local regression and the
California and house probes require nonnegative differences. These
are descriptive checks on the extension. For the full decision,
including source provenance and feature-dependent masks, see the
[paired review](../README.md).

The seven metadata columns count mean supported catalog memberships.
They use width and missingness, or width and class count for TabArena.
Catalogs overlap. The local columns instead use feature descriptors
from 17 classification and three regression tables. Both diagnostics
use 100 seeded subsamples per reference. See the [catalog method](../catalog/README.md).
The [leaders](leaders.json) retain ties and every undominated policy
for each stated set of measures. A policy dominates another when it
matches or exceeds every measure in that set and improves at least one.
No learner ran and no real labels entered ranking.

## Frozen recipes and identities

[Recipe inputs](recipes.json) list classification rank divisors in
order for mix-1 through mix-9. The three factors apply to numeric-only
tables, widths 17–32 and widths above 32. Mix-0 uses unit weights
(Margin). Mix-6 is the paired control. Quota variants use the original
Behavior and Native plans. The latter is distinct from the native
upstream baseline. Sparse, Support and Useful reuse Breadth classification
and their frozen regression shape, noise, neighbor and allocation
settings. The paired recipes remain [unchanged](../recipe.json).

Every non-baseline policy delivered 1,008 identities per inventory.
Each ledger includes address, identity, acceptance and delivery for
all proposals. The SHA-256 indices cover [blocks 48–55](ledgers-48.csv)
and [blocks 56–63](ledgers-56.csv). The [block receipts](receipts.json)
pin all raw replay outputs, including machine-specific timing.
Per-reference rows are available for [additional challengers](panels/)
and the existing [revised split](../primary-panels.csv),
[nine-wide](../nine-panels.csv), [mix-6](../control-panels.csv) and
[native](../native-panels.csv).

## Replay

Use the [paired setup](../../paired.md) with its retained synthetic
banks, numeric freezes, audited metadata and cached feature inputs.
Use fresh output directories. The scripts do not generate or tune
policies. They check all four paired controls against their prior
coverage, q10, behavior, metadata and local per-table hits.

```bash
R="$O/open-challengers"
python "$S/open_challengers.py" "$O" "$W" "$R" "${audit_inputs[@]}"
python "$S/open_report.py" "$R" "$W" "$O/open-summary"
python "$S/open_catalog.py" "$O" "$W" "$R" "$O/open-summary/catalog"
```
