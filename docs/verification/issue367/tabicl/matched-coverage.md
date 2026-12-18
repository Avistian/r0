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
