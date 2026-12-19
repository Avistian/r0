# How many fresh tables can the same recipe supply?

The [corrected draw](context-replay.md) is a working starting point for
training. This exercise asks whether we could build a **second** 10,000-table
bank with exactly the same family and task counts, without ever reusing a
source from the first. Count a graph once even if two generator policies
deliver different views of it. Hold the original assignment of each shared
source fixed. Do this before generating a single new example.

## Begin with a prediction

The signed collection has 32,678 candidate records. History and Nine-wide
share 2,845 source graphs. This leaves 29,833 distinct sources, including
the 10,000 already used. There are 19,833 left. Can the next batch of
10,000 be drawn from them?

No. The [51 quotas](context-catalog/scale-stock.csv) constrain which
examples are interchangeable. An extra regression graph cannot fill a
binary slot. A binary example with balanced labels cannot fill a slot
reserved for a small minority. The relevant unit is the number of usable
examples **within each quota**.

| Shortage | Required | Unused | Short by | Of the unused, simple binary or two-level regression |
|---|---:|---:|---:|---:|
| Graph binary, at most 612 minority labels | 1,680 | 267 | 1,413 | 246 |
| Graph binary, above 612 minority labels | 1,270 | 1,043 | 227 | 336 |
| History regression | 918 | 763 | 155 | 10 |
| Native regression | 917 | 701 | 216 | 17 |
| Nine-wide regression | 917 | 910 | 7 | 20 |
| Total across five short cells | 5,702 | 3,684 | 2,018 | 629 |

The other 46 cells have sufficient raw counts. The 612 boundary applies to
the 3,072 labeled rows. At most 153 of the 768 labels in any of four
stratified windows then belong to the minority class.

## Apply the quality limits before budgeting

1. Within each cell count the smaller of the remaining stock and the quota.
   Summing gives an optimistic ceiling of **7,982** out of 10,000.
2. Count the minimum number of flagged examples forced by this ceiling.
   For example, only 21 of the 267 remaining small-minority graphs are
   unflagged. Using all 267 would require using 246 simple examples.
3. Across the two short binary cells that gives 582 simple tasks. The
   original ceiling is 166, forcing at least 416 additional replacements.
   Across the three short regression cells, 47 have at most two target
   values. Their ceiling is 33, forcing at least 14 more replacements.
4. Subtract 430 from 7,982. **At most 7,552** old candidates can fill the
   second bank. At least **2,448 additional qualifying sources** must come
   from outside this collection. This bound allows every new table to
   pass. Other quality and coverage requirements can increase the need.

The [probe](contrast_probes.py) calls a binary table simple when a
[single split](binary_signal.py) scores at least .80 in both selection
samples. Skill is the constant model's Brier loss minus the split's loss,
divided by their sum. For a positive baseline, .80 means the split's
loss is at most one ninth of the constant's. Only labeled rows supply
these samples. The third probe sample remains separate.
The [original quality rules](matched_coverage.py) also require at least
1,667 useful examples in each task, 5,000 tables with categorical predictors,
800 with missing values, 150 with at most four features, 200 with more
than 64, and 1,334 imbalanced binary examples. All of these counts matter.
The first corrected draw had zero simple binary and zero two-level
regression examples. Matching the two upper limits alone would still allow
a shift in training difficulty.

## Check the arithmetic

From this directory run `python scale_stock.py`. The public replay uses
only the standard library and the signed anonymous counts. In the CSV,
`eligible` counts the original supply, `first` is the first draw's quota,
and `left` excludes every first-draw source. Both flag counts refer to
unused examples after applying the selected mask rule.

To repeat the private census from the repository root with the retained
first-draw observations, run

```bash
set -eu
DOC=docs/verification/issue367/tabicl
OUT=outputs/issue367-tabicl/identity
scratch=$(mktemp -d)
python "$DOC/scale_stock.py" export --measured "$OUT/context-redraw-v2" \
  --index "$OUT/repeat/selected/search-repeat/index.json" \
  --out "$scratch/stock.csv"
cmp "$scratch/stock.csv" "$DOC/context-catalog/scale-stock.csv"
```

This checks all eight groups against the selection receipts. It assigns
each shared source using its two labeled contexts, restores the 6% mask
rule where applicable, verifies the 10,000 chosen payloads by their
recorded identities and hashes, and counts by original family and class
count. The [first-draw replay](context-replay.md) describes the separate
byte checks on the actual tables. A second implementation reproduced
the 51 inventory counts using the original selector on both recorded
measurement passes. An integer program independently recovered 7,552
by maximizing the number used under the 51 quotas and the two flag limits.

## Keep the experiment interpretable

The next collection should be disjoint **from the selected draw**. Other
earlier development recipes drew from this same candidate bank. A source
left out of the selected draw can have appeared in those experiments.
Preserve the two original 10,000-update parents as the reference before
any new pass. Freeze all new addresses, labeled partitions and controls
before training, and retain every refusal. The comparison needs the same
two seeds, optimizer settings, updates, target exposure, prediction rules
and evaluation datasets. Show distribution changes alongside scores.
A second collection can measure additional exposure to unseen tasks. It
does not by itself validate a model, establish parity with the release,
or redefine the original mixture decision.

The [replenishment plan](scale-sampling.md) describes the source
addresses, regression surplus, quality checks and expansion rule.
