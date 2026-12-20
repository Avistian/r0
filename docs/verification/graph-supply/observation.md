# Recovering the missing-value rule from the frozen selection

## What the speed tests left out

The original 10,000 selected examples for #367 included 9,351
graph tables and 649 Equal-weight tables. The engineering trial uses
9,350 and 650 to honor an exact 93.5% / 6.5% contract in every 200.
That moves one History regression example per 10,000. The eight source
groups and their role in the original selection are documented in the
[selection records](../issue367/tabicl/context-catalog/scale-stock.csv).
The speed tests preserved the source and class quotas. The selected
population also contained an observation rule that was absent from the
original GPU trials. An exact reproduction needs to check both.

There are two distinct routes to missing values.

1. Supplementary bank slots may request a random or conditional
   observation mask at one of four rates. Some History and Nine-wide
   tables already have missing observations. These account for **711**
   of the 10,000 archived tables.
2. A second draw considers only fresh, History and Nine-wide tables
   with complete labeled contexts. It selects a nominal 6% of the
   eligible contexts. Exactly **404** of the selected 10,000 received
   this extra mask. The rule is deterministic for the labeled context.
   The final archive contained **1,115** tables with missing values.

## Reconstruct the frozen draw

The [offline checker](../../../scripts/graph_supply_audit/observation.py)
verifies the eight source manifests and the selected index against the
[original replay metadata](../issue367/tabicl/context-catalog/context-replay.json)
and [selection record](../issue367/tabicl/context-catalog/selection.json).
It resolves source presentations by identity. This matters because a wide
presentation can carry a supplementary display label. For each selected
base it verifies the source digest, decodes all values and the labeled
target prefix, and rebuilds the key.

The key uses the labeled shape, count of categorical columns, class count,
canonical little-endian arrays and normalized zeros and missing values.
The double-precision serialization follows the archive. Generated arrays
and delivery stay FP32. Neither query rows nor their target labels choose
the mask. The first four digest bytes decide eligibility, and later bytes
select the rate, mode and random seed. In conditional mode a retained
predictor determines observation probability via its midrank among the
labeled rows. Apply the same rule to the entire table.

All [10,000 context hashes](observed-stock.csv) and decisions matched.
All 404 variants reproduced the archived feature values and masks,
column types and labeled targets. There were 204 random and 200
conditional variants. These are replay checks against retained synthetic
data. They neither compare real evaluation rows nor count as new tables.
The timing column covers context-key and masking work only.

For the other 1,329 typed supplementary slots, recover the original
source requests from three pinned manifests and verify class, balance
and mask frequency by cell. The [eleven reconstructed templates](observation-templates.csv)
include 649 complete supplementary slots and 680 masks. The other
2,171 typed slots use the fresh rule. For new draws the template
assignment is deterministic within the original quotas. Supplementary
seeds change with the proposal address. A rejection cannot switch the
slot to an easier class or turn off a requested supplementary mask.

## Online qualification candidate

[C128M6](../../../scripts/graph_supply/observation.py) applies the new
policy in Stage A only. It also floors Stage A width at two, so a
conditional driver can remain observed while another predictor is
masked. This affects the single-column mass for all task types.
The [full planning pass](schedule-masked.csv) visits the same
49,057,200 / 822,400 / 120,400 slots as the earlier C128 proposal.
Only the Stage A law changes. The longer stages remain graph-only.

## One fresh cycle

Generate the first 10,000 slots of the two-window diagnostic with
the new rule on two local CPU workers. Slot roles and proposal address
ranges match the original diagnostic. Stage A now excludes one-column
tables, and the graph draws come from another host. Every filled slot
passes the predictor and target screens, the ExtraTrees check and
model packing. A new mask triggers fresh checks. A constant after
masking, loss of a required missing value or a failed signal test forces
a new draw. Reverting to the easier unmasked table is forbidden.

The [CPU receipt](previous-cpu-supply.csv) accounts for 27,257 proposals,
including 17,257 refusals. The 10,000 accepted tables comprise 7,491 fresh
graph fits, 1,859 additional draws and 650 Equal-weight examples. At most
four disjoint samples came from any graph. The [observation records](previous-observation-census.csv)
give the following breakdown.

| Source | Accepted | Already missing | Added random | Added conditional | Refused after masking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | 2,171 | 0 | 54 | 46 | 4 |
| Supplementary | 1,329 | 0 | 341 | 339 | 56 |
| Native | 1,946 | 0 | 0 | 0 | 0 |
| History | 1,952 | 143 | 41 | 52 | 0 |
| Nine-wide | 1,952 | 0 | 66 | 58 | 4 |
| Equal-weight | 650 | Unmeasured | 0 | 0 | 0 |

All 680 preassigned supplementary masks were delivered. The extra
context-dependent rule selected 317 of the other accepted inputs.
These counts sum to 997 masking operations on accepted inputs. In total
1,140 graph tables contained missing predictors in the labeled prefix.
The 64 masked refusals were 46 failed signal screens, 17 losses of active
columns and one failure to realize required missingness. The graph
worker reported 10.30 seconds inside the observation rule. This excludes
the original generation cost of replacement draws.

## Does the composition still match?

**Only in part.** The 51 class and source counts, adjusted for one
History regression moving to Equal-weight, and the two binary quotas
are preserved. [The broader census](categorical-coverage.csv) reveals
a gap that counting sources alone would miss.

| Descriptive count in 10,000 | Frozen selection | Proposed variable-size cycle |
| --- | ---: | ---: |
| Binary / multiclass / regression | 3,334 / 3,333 / 3,333 | 3,334 / 3,333 / 3,333 |
| At least one categorical feature | 7,197 | 6,629 |
| All features categorical | 718 | 790 |
| Categorical features | 146,345 | 108,130 |
| All columns | 363,399 | 288,710 |
| Up to four columns | 409 | 538 |
| More than 64 columns | 861 | 565 |

The largest difference in wide examples comes from the supplementary
source, with 638 in the bank and 97 in this cycle. Other sources gain
wide examples. The count of categorical examples drops by 128 for binary,
288 for multiclass and 152 for regression. The original source includes
4,096 rows per table, offline ranking, duplicate rejection and a targeted
supplementary grid. The new draw uses independently sampled dimensions
across roles. Average width drops from 36.34 to 28.87 columns. The
proposal records describe declared column kinds. The learner also
incurs the cost of any constant predictors.

To isolate a possible explanation, split the data by the six sources
and width bands up to 4, 5–24, 25–64 and above 64. Multiply the
categorical fraction observed in each new cell by that cell's count
in the original selection. Summing [all 24 products](width-standardization.csv)
gives an estimated 6,562 tables with a categorical predictor. Changing
source and width frequencies alone would not have restored 7,197
*at those conditional rates*. This calculation is descriptive. It cannot
separate changes in length, schema proposals, rejection, selection or
sampling variability.

The [original population rules](../issue367/tabicl/matched_coverage.py)
had minimum counts of 5,000 categorical, 800 missing, 150 narrow and 200
wide. This new cycle clears those numerical floors on the reported
statistics. It falls short of the original 800-wide ranking target.
The [support-only comparison](signal.md) adapts the signal and simplicity
checks to the new lengths. It does not rerun original full-table tests,
near-duplicate checks or the joint coverage search. Keep this systems
candidate separate from the archived selection.

The [offline coverage audit](../../../scripts/graph_supply_audit/breadth.py)
checks the signed selection inputs and the fresh proposal and delivery
records. It does not open a real evaluation dataset or train a learner.
