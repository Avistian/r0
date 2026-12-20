# A second sample of 10,000 support prefixes

The [initial cycle](signal.md) used 10,000 short-trial positions and
their corresponding archive entries. This check uses the second
10,000 positions in the first planned 40,000-table Stage A window.
Positions are zero-based, from 10,000 through 19,999. Arrival order
does not determine membership. The rule and range were fixed before
rebuilding or scoring the prefixes. The two streams share the plan,
source and class assignments, support lengths and scheduled dimensions.
The screened run adds the labeled-support exclusion and uses the
[updated arithmetic guard](parity-checks.md).

1. [Rebuild the batches](rebuild_sample.py) at the matching source
   version. Reconstruct the parent before each disjoint draw. Check
   all 305 ordered input digests against the learner-facing values,
   normalization and labels, covering every one of the first 40,000
   positions. Only selected labeled prefixes go into the diagnostic.
2. [Match and measure](scan_sample.py) one original #367 archive
   presentation per task, with the original 51 cell quotas adjusted by
   the one History transfer. Check the original full-support scores,
   shortened scores, ordinary screen and the four fresh permutations.
3. [Pair the results](pair_sample.py) on slot, task, support, height,
   exact archive identity and scores, including the independent
   re-splits of the archive. A new accepted address can legitimately
   follow a refusal. A parent change can alter subsequent draws at
   unchanged slot addresses. Report these separately. Compare the
   results by source and task without selecting a new diagnostic split.

The ordinary comparison measures **admission**. The four additional
splits measure sensitivity on those same supports. No part of this
experiment measures generalization to real data, establishes a winning
architecture or uses query labels to choose a synthetic table.

## Check the online implementation separately

The CPU experiments used [an audit wrapper](../../../scripts/graph_supply_audit/screened.py)
around the original admission and packing functions. Future training
can use the [online rule](../../../scripts/graph_supply/support_screen.py)
without loading the archive or patching those functions. The programmed
rule applies only to admitted support. It retains multiclass examples.
For a regression, it excludes targets taking at most two values on
the selected support slices. For a binary task, it fits one split on
three fifths of each of the first two slices. The gain is measured by
the reduction in Brier loss relative to the training prior. The
symmetric relative score must be at least 0.8 on **both** held-out
parts for exclusion. The score is (baseline − loss) / (baseline + loss).
A score of 0.8 therefore requires a loss at most one ninth of baseline.
The first fitted rule is checked again on the third slice for reporting
only. A second check permutes the labels. Neither can change admission.

The [independent comparison](compare_screen.py) took all 20,000
reconstructed supports from both arms. It checked the admission rule,
third-slice decision and shuffled score against the reference on the same
inputs. There were [zero differences](rule-comparison.csv). The control
flagged 363 simple binary tasks, including 334 that confirmed on the
third slice, and 72 two-level regressions. The screened sample contained
none of either type **by construction** on the selection split.
Each arm also had 3,333 multiclass tasks exempt from this rule.

## What changed in the new sample?

All 305 batches in each arm reproduced the recorded prepared bytes.
The [control](control-sample-receipt.csv) and [screened](screened-sample-receipt.csv)
receipts include different plan and batch hashes. All 10,000 slot pairs
matched on their archive identities and measurements. The two fresh
streams retained the [same underlying draw](sample-overlap.csv) for
8,956 slots. All 8,956 yielded identical signal scores.

| Test | Control | Screened | Same shortened archive sample |
| --- | ---: | ---: | ---: |
| Useful on both checks, out of 10,000 | 5,549 | 5,732 | 5,409 |
| Hard on both checks | 226 | 236 | 253 |
| Simple binary on the admission split | 363 | 0 | 14 |
| Two-level regression on the admission split | 72 | 0 | 9 |
| Binary flagged on ≥3 of the 4 fresh splits | 313 | 16 | 4 |
| Binary also confirmed on ≥3 fresh splits | 295 | 15 | 1 |
| Confirmed after training-label shuffle on any fresh split | 0 | 0 | 0 |

Compare [control](control-sample-signal.csv) and [screened scores](screened-sample-signal.csv),
then [control](control-sample-permutations.csv) and [screened permutation counts](screened-sample-permutations.csv).
The fresh checks include 3,334 binary, 3,333 multiclass and 3,333 regression tasks.
A flag in a majority of four requires at least three. In a single fresh
split, an average of 330.5 binary control tasks confirmed, compared with
34.25 after screening and 6 on the matched archive. The counts fall
substantially. Some shortcuts remain.

In the [paired comparison](sample-movements.csv), 349 positions gained
useful signal and 166 lost it. The net increase of 183 comprised 159
binary and 24 regression positions. The multiclass count was unchanged
despite 16 gains and 16 losses. Binary and regression tasks can change
after a new overflow grant or a different earlier accepted parent.
The screened run retained 1,719 imbalanced cases versus 1,720 before,
1,191 with missingness versus 1,180 and 6,576 with categorical values
versus 6,565. Among 274,118 physical columns, 254,914 were active after
screening. That compares with 360,217 active out of 363,399 on the
matched archive. The archive has substantially more wide tables and
varying categories. Its original full-support score of 9,547 out of
10,000 uses much longer supports and prior selection. Neither of the
short synthetic streams duplicates that experience.
