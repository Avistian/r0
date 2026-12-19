# Which examples does the selected generator reach?

There are three questions here. The first is whether a candidate resembles
older synthetic proposals. The second is whether examples like a real
table's inputs appear in the training population. The third is whether
the predictor learns to use the relationships. The first two checks
use no development query outcomes. They describe the [frozen sets](matched-selection.md).
Only the [training comparison](matched-plan.md) tests the third.

## Synthetic reference coverage

We measured all 32 [historical panels](coverage-replay.md) again.
These panels were disjoint from the 32 used for the search. Replaying
Native, the two original control draws and the all-graph draw reproduced
all four previous summaries. The [saved results](matched-historical.json)
include both primary and lower-decile coverage. The averages below
describe the accepted physical draws before splitting into windows.

| Population | Classification | Lower decile | Regression | Lower decile | Passing panels |
|---|---:|---:|---:|---:|---:|
| Historical Native generator | .8758 | .8713 | .8812 | .8755 | 29/32 |
| Control A | .8372 | .8152 | .8265 | .7938 | 0/32 |
| Control B | .8430 | .8193 | .8406 | .7982 | 0/32 |
| Graphs only | .6445 | .6262 | .6844 | .6479 | 0/32 |
| Matched equal | .6904 | .6601 | .7183 | .6761 | 0/32 |
| Matched Native | .7254 | .6993 | .7733 | .7312 | 0/32 |
| Matched History and Nine | .7411 | .7109 | .7925 | .7523 | 0/32 |
| Challenger | .7533 | .7333 | .7592 | .7550 | 0/32 |

A panel passes when both the primary estimate and the lower decile
of 20 subsamples reach .85 for classification and .80 for regression.
Each cell above averages a per-panel statistic. For example, the
challenger's .7333 is the mean of 32 separate lower deciles.

The [search criteria](matched-search.md) asked for more rare binary
tasks, explicit categorical predictors, missingness and wider support
while retaining useful signal. All 72 candidate indexes cleared those
minimums. **None of the four chosen draws cleared the older two-task
coverage test on a single panel.** No result here establishes the older
generator acceptance criterion. Nor can that criterion alone rank
trained predictors. A catalogue test using coarser bins also illustrates
the distinction. The challenger covered a mean 33.75 of 38 TabArena
classification entries and 12 of 13 regression entries. Native covered
29 and 11. Catalogue membership only tests selected attributes.

## Development context features

After freezing all four draws, we compared the actual input columns of
48 development datasets with the synthetic draws. Each comparison
samples at most 614 labeled rows without replacement from the context,
ignores their labels and leaves the queries untouched. Six datasets have
fewer than 614 available rows. We drew 100 contexts per dataset and
matched synthetic sample counts separately by task on each panel.

For each real context, locate the nearest historical anchor in eight
standardized feature descriptors. Its distance to the third other anchor
sets the local radius. A hit means there is a candidate inside or on
that radius around the real context. The same candidate can cover many
contexts. Repeating the sampling gives the [following hit fractions](matched-contexts.json).
The all-dataset column weights each dataset equally, so it assigns
29 of 48 parts to binary classification. The skill comparison gives the
three tasks equal weight.

| Population | Binary | Multiclass | Regression | All datasets |
|---|---:|---:|---:|---:|
| Historical anchor | .561 | .683 | .770 | .631 |
| Control A | .534 | .611 | .752 | .600 |
| Control B | .535 | .627 | .727 | .596 |
| Graphs only | .611 | .515 | .815 | .648 |
| Matched equal | .605 | .580 | .715 | .629 |
| Matched Native | .603 | .588 | .776 | .644 |
| Matched History and Nine | .608 | .585 | .754 | .641 |
| Challenger | .609 | .583 | .765 | .644 |

All four mixed draws improve on the control for binary contexts.
All four lose ground on multiclass contexts. The graph-only draw has
the highest all-dataset hit rate, yet [lost overall skill](graph-results.md).
A neighbor in feature space can have a very different target function.
The comparison covers only these descriptors and these datasets.

## Reproduce the checks

Set the same paths as in the [offline selection](matched-search.md).
Use a fresh destination for each summary and its adjacent private JSONL.
The [checker](matched_diagnostics.py) revalidates the historical bank,
frozen selections, prior reports and development identities before writing.

```bash
export PYTHONPATH="$PWD/scripts/mixture366:$DOC:$PWD/scripts/mixture367:$PWD/scripts:$PWD/src"
for kind in historical contexts
do
  python -P "$DOC/matched_diagnostics.py" --root "$OUT" --seal "$SEAL" \
    --pool "$S1" --bank "$SOURCE366" --tables "$TABLES" \
    --control "$BASE/reference.json" --kind "$kind" --out "$OUT/replay-$kind.json"
  cmp "$OUT/replay-$kind.json" "$DOC/matched-$kind.json"
done
```

The replay uses preexisting local tables, the reference predictions for
identity checks and the verified source banks. It contains no sampling
or fitting of model parameters on the development data.

## Are the missing neighbors absent or just infrequent?

We [replayed each anchor](coverage_gaps.py) in all eight populations,
including Native, on every historical panel. The program had to
recover all 512 primary observations at the original six-decimal
precision. It then counted **all** the neighbors of each anchor.
The radius, feature scaling and sampled anchors stay fixed. For an
equal-size draw we use the exact [sampling probability](matched-search.md).
For the full set a hit means there is at least one such neighbor
anywhere in that population. This larger search is easier and the
populations have different sizes. The full-set statistic cannot
substitute for the equal-size test.

| Training population | Classification, expected | Classification, full | Regression, expected | Regression, full |
|---|---:|---:|---:|---:|
| Control A | .8366 | .9991 | .8219 | .9987 |
| Control B | .8351 | .9987 | .8235 | .9991 |
| Graphs only | .6468 | .9410 | .6756 | .9524 |
| Matched equal | .6874 | .9851 | .7113 | .9810 |
| Matched Native | .7262 | .9879 | .7679 | .9851 |
| Matched History and Nine | .7383 | .9888 | .7789 | .9860 |
| Challenger | .7531 | .9893 | .7851 | .9764 |

For the challenger, most of the gap to universal coverage comes from
how rarely some inputs occur. In classification the expected equal-size
draw misses 24.69% of neighborhoods. Only 1.07% remain empty across the
full classification pool. The regression figures are 21.49% and 2.36%.
These figures weight the 32 panels equally.

The [group counts](matched-gaps.json) pool individual anchor occurrences
as triples of total, hits in the original sample, and hits in the full
set. Of 17,124 classification anchors and 10,034 regression anchors,
**none contained missing values or exceeded 64 columns**. Only 55
had at most four features. The score therefore cannot reward matching
a reference with missing data or more than 64 inputs. Including those
examples in a finite training draw can still change its score.

Among 3,804 classification anchors with no low-cardinality feature,
the challenger's original sample hit 2,591 and the full set hit 3,782.
For 4,911 regression anchors with 5–16 columns it hit 3,491 and 4,775
respectively. These are groups where the new priority on breadth came
with sparse coverage. Here a low-cardinality feature has at most ten
observed values, irrespective of how the model encodes it.

### Why these diagnostics are useful

We recomputed the anchor radii and coverage after omitting each of
the eight descriptors in turn, retaining the original equal-size
draw. Compare the candidate gap to Native before and after each
omission. Dropping the low-cardinality fraction shrank that gap
for all graphs by .1024 on classification and .0868 on regression.
On the challenger, the gaps shrank most when dropping that fraction
for classification (.0200) and width for regression (.0382). The
descriptors are correlated, and removing one also changes the radii.
The differences cannot be added or interpreted as causal effects.

For a new generation study, preserve counts for ordinary complete
small tables alongside the targeted draws. Verify their proportions
independently, as well as asking whether any neighbor exists. Keep
the feature-only checks separate from predictive performance.

To repeat this analysis, keep the historical JSONL alongside its
summary under `$OUT`, using `matched-historical` as the stem.

```bash
python -P "$DOC/coverage_gaps.py" --root "$OUT" --seal "$SEAL" \
  --pool "$S1" --bank "$SOURCE366" --out "$OUT/replay-gaps.json"
cmp "$OUT/replay-gaps.json" "$DOC/matched-gaps.json"
```
