# CC18 and TabArena feature coverage

**HOLD for all four candidates.** We measured ten CC18 tables and no
TabArena tables. The Revised split gained 0.307 expected matches on
these ten tables. Its 95% block interval includes zero. History and
candidate 6 gained on this subset with positive lower bounds. Neither
result establishes full benchmark coverage.

| Suite | Original | Excluded | Too short | Eligible | Measured | Missing eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CC18 | 72 | 4 | 4 | 64 | 10 | 54 |
| TabArena classification | 38 | 0 | 0 | 38 | 0 | 38 |
| TabArena regression | 13 | 0 | 0 | 13 | 0 | 13 |

[All 123 IDs and dispositions](availability.csv) · [Per-reference counts](hits.csv)
· [Decisions](summary.json) · [Offline reproduction and pack contract](run.md)

## Expected matches out of ten CC18 tables

| Frozen profile | Matches | Gain over native | 95% block interval for gain | Block wins |
| --- | ---: | ---: | ---: | ---: |
| Native | 5.9972 | — | — | — |
| Revised split | 6.3044 | +0.3072 | −0.1494 to +0.7578 | 11/16 |
| Nine-wide | 6.2959 | +0.2988 | −0.1556 to +0.7509 | 11/16 |
| History | 6.2928 | +0.2956 | +0.0150 to +0.5944 | 10/16 |
| Historical candidate 6 | 6.5084 | +0.5113 | +0.1778 to +0.8763 | 11/16 |

The [frozen candidates](../search/strata/paired-results/history/README.md)
use unequal proposal budgets. Candidate 6 is a historical comparator.
The equal-weight learner control is outside this audit. No profiles
were tuned or selected, no learner ran and no real rows entered training.

All 320 table/reference rows matched the earlier ten-table replay by
OpenML ID, seed, matched count and all five profile counts. The earlier
name-keyed CSV has SHA-256
`f1134f3d81ebc4b4b1572334b130f891b6f30214033c7de9dd13b98e31982d56`.
The retained CSV uses dataset IDs. KD-tree and dense recounts agreed
on all 1,600 profile counts. Only the ten IDs in [the manifest](manifest.csv)
have measured feature evidence in this audit. The [wider local comparison](../search/strata/paired-results/local/README.md)
and [catalog coverage](../search/strata/paired-results/history/README.md)
answer separate questions.

## What counts as a pass

For **each** profile calculate the mean number of matching tables
minus native within each suite, weighting each dataset ID equally.
Require strictly positive gains on both CC18 and TabArena. A tie,
an empty suite or any unmeasured ID in the stated scope keeps the
joint decision on HOLD. TabArena also has separate task summaries.
The bootstrap intervals describe uncertainty conditional on the supplied
tables. They do not sample new datasets or determine this point-estimate gate.

The full decision covers the original 72 and 51 IDs. The separate
eligible decision excludes protected or precautionary aliases and tables
too small for a context. It still requires every eligible ID. Even a
complete eligible pack cannot establish a full CC18 pass under this
protocol. Missing observations never become zero matches.

## Scope and exclusions

[scope.csv](scope.csv) locks IDs, tasks, row counts and predictor widths.
CC18 uses the 72 tagged IDs from the public [TabDPT split inventory](https://github.com/layer6ai-labs/TabDPT-training/blob/af0340c5cdebe2ceb6b94c09d6f9564ee80b89df/data_splits/cls_datasets.csv)
(SHA-256 `8f1be12d872af653a47da8c93f7f1daeddf903cc53b3ba1bb18d340c0a091806`).
Subtract one target column. IDs and widths match the [frozen catalog](../search/strata/paired-results/catalog/CC18-classification-1.csv).
TabArena v0.1 uses all 51 [published descriptors](../search/robust/tabarena.csv),
with zero classes identifying regression. Shared origins across suites
are possible. We never pool the two suites as 123 independent datasets.

Before opening feature files, exclude CC18 IDs 23 (CMC), 44 (Spambase)
and 1510 (WDBC) for protected-origin risk. Also exclude ID 1480 (ILPD)
as a precaution following the [earlier replacement](https://github.com/Avistian/r0/pull/67).
The inventory lines 51, 156, 173 and 92 give these aliases. The
[older local CMC diagnostic](../search/shapes/README.md) used a separate
feature projection. Its presence does not establish a safe independent
origin. This audit reads neither that file nor protected assets.

IDs 40994 and 6332 have 540 rows each, 23381 has 500 and 1063 has
522. We keep them visible as SHORT. Drawing 614 distinct rows from
any of them is impossible. No replacement sampling, smaller context or
surrogate table is substituted.
