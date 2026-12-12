# Which mixture should we carry into #367?

> **Historical result.** See the [latest decision](../robust/README.md) for the next two searches and TabArena diagnostics.

**Keep balanced6 as the fallback. Eligibility remains HOLD.** The 11-family
mix cleared the four synthetic limits on this panel. It tied the independent
native baseline on nine CC18 datasets and trailed on the expanded
[17-table row-level audit](extra_real.md). It does not demonstrate a real-data
advantage. No real data entered generation, proposal scoring or the ranking.

[Recipe](best.json) + [required base](incumbent.json) · [Rank and hashes](standings.json) ·
[Family accounting](families.csv) · [Shape accounting](shapes.csv) · [Replay](replay.json) ·
[Raw profile summaries](profiles.json) · [Search and reproduction](run.md) · [Production plan](production.md)

## Fresh synthetic comparison

Each row requested 1,200 draws. Classification ET passes and weak draws use
the same pre-filter scored classification denominator. Seconds include
rejected generation and postprocessing per delivery, excluding audit probes.
The native reference is outside the ranking. The incumbent is seven families,
plus6 is the previous [13-family leader](../catalog/README.md).

| Recipe | Scored | Delivered | Clf / reg coverage % | ET passes | Weak | Worker s | CC18 / 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1200 | 877 | 86.83 / 87.46 | 539/800 | 211 | 0.484 | 7 |
| balanced6 | 1200 | 1139 | 85.16 / 80.86 | 787/800 | 11 | 0.660 | 7 |
| balanced12 | 1200 | 1126 | 84.79 / 82.18 | 773/800 | 16 | 0.653 | 6 |
| plus6 | 1200 | 1133 | 84.04 / 80.53 | 782/800 | 15 | 0.722 | 6 |
| incumbent | 1200 | 1158 | 83.67 / 83.83 | 799/800 | 1 | 0.515 | 7 |
| balanced18 | 1197 | 1103 | 83.86 / 77.56 | 762/798 | 22 | 0.736 | 5 |
| weighted12 | 1200 | 1132 | 82.00 / 78.55 | 780/800 | 9 | 0.483 | 6 |
| weighted18 | 1198 | 1101 | 82.37 / 76.57 | 754/799 | 19 | 0.602 | 6 |
| weighted6 | 1200 | 1142 | 80.89 / 81.52 | 784/800 | 4 | 0.551 | 6 |
| balanced24 | 1194 | 1105 | 81.82 / 73.93 | 765/797 | 17 | 0.688 | 6 |
| weighted24 | 1200 | 1114 | 77.92 / 74.59 | 769/800 | 18 | 0.511 | 6 |

**Sensitivity matters.** Across [100 subsamples](sensitivity.json) of the
same bank, balanced6 classification coverage had a median of 84.6% and a
5th–95th percentile range of 82.4–86.5%. Regression was 81.5% (79.2–83.2%).
[Probe pattern coverage](behavior.json) was 64.9% and 81.0%, versus native
90.7% and 85.8%. Matching input statistics can mask easier predictions.

## How well do the shapes match hundreds of open datasets?

Each cell below gives mean counts of datasets whose **width and missingness
bin** contains at least five accepted synthetic tables, over 100 equal-size
resamples. These counts do not test feature correlations, labels or prediction.
The 72 CC18 IDs are a subset of OpenML. BeyondArena can overlap with OpenML.
Keep each denominator separate. The primary ranking above is unchanged.

| Recipe | OpenML clf / 394 | OpenML reg / 103 | CC18 / 72 | BeyondArena clf / 98 | BeyondArena reg / 44 |
|---|---:|---:|---:|---:|---:|
| baseline | 222.00 | 75.00 | 41.00 | 30.00 | 20.00 |
| balanced6 | 226.43 | 75.00 | 42.03 | 33.76 | 20.00 |
| balanced12 | 226.23 | 75.00 | 42.01 | 33.63 | 20.00 |
| plus6 | 226.29 | 75.00 | 42.03 | 33.69 | 20.00 |
| incumbent | 228.10 | 75.00 | 42.30 | 34.64 | 20.00 |
| balanced18 | 225.15 | 75.00 | 41.77 | 32.73 | 20.00 |
| weighted12 | 226.22 | 75.00 | 42.00 | 33.61 | 20.00 |
| weighted18 | 225.39 | 75.00 | 41.87 | 33.00 | 20.00 |
| weighted6 | 226.55 | 75.00 | 42.09 | 33.91 | 20.00 |
| balanced24 | 224.06 | 75.00 | 41.48 | 31.75 | 20.00 |
| weighted24 | 224.92 | 75.00 | 41.66 | 32.45 | 20.00 |

[Counts, sparse bins, distances and source hashes](open.json). The threshold
of five is an exploratory density diagnostic. Requiring just one match changes
the OpenML classification result to 253.92 versus native 262.00. The mean
total variation distances for classification are 0.401 vs 0.433 (lower is closer).
No single summary establishes representativeness.

### What shorter contexts and wider tables could change

Count datasets with at least one query row after the stated context, no more
than the stated width, and 2–10 known classes for classification. This is a
**feasibility estimate**. It assumes variable query length and ignores missing
value handling, category cardinalities, split rules, label availability and
resource limits. The tested schedule fixes 614 context and 410 query rows.

| Panel | 614 × 64 | 614 × 256 | 128 × 64 | 128 × 256 |
|---|---:|---:|---:|---:|
| OpenML-classification | 156 | 179 | 297 | 324 |
| OpenML-regression | 80 | 93 | 83 | 97 |
| CC18-classification | 44 | 53 | 50 | 59 |
| BeyondArena-classification | 45 | 59 | 63 | 79 |
| BeyondArena-regression | 24 | 31 | 31 | 38 |

## Does it repeat on fresh tasks?

[Independent repeat](replication.json) with 1,200 scored proposals per row,
549 matched classification and 302 regression examples per accepted comparison.
The new seed did **not** confirm 85% classification coverage. Preserve the
selected fallback and the prior recipes. Do not select again on this repeat.

| Recipe | Delivered | Clf / reg coverage % | ET passes | Weak | CC18 / 9 |
|---|---:|---:|---:|---:|---:|
| Native | 865 | 86.34 / 86.09 | 549/800 | 211/800 | 5 |
| Incumbent | 1,150 | 84.15 / 84.77 | 796/800 | 3/800 | 7 |
| plus6 | 1,137 | 82.88 / 87.75 | 786/800 | 13/800 | 7 |
| balanced6 | 1,130 | 82.88 / 86.76 | 779/800 | 19/800 | 5 |

The 52% augmented graph proposal became 582/1,139 accepted on the first
panel. It preserves graph inputs and alters the classification response.
The rest includes six response families plus four catalogue families at
2% parents-tabiclv2, 1% tree graph, 1% direct forest and 2% soft-pruned
tree. [Replay](replay.json) verified 1,200 addresses. Among accepted
draws, 460 structural bins and 339 binned probe patterns were occupied.
These coarse bins are not independent mechanisms or proof of transfer.
Reconstructed I2 at 4.243 seconds still exceeds 0.75 seconds. The
fast external graph path cannot substitute for that measurement.

## Short-context stress test

Keep 64 query rows (614–677) and the frozen response fixed. Use the first
N context rows on each of the same 1,200 synthetic tables. The response
itself was calibrated on 614 context rows. This [paired test](context.json)
isolates label scarcity and does not establish a new generation law.

| Context | OpenML clf / reg able to fit N + 64 | ET clf / 800 | Weak / 800 | ET reg / 400 |
|---:|---:|---:|---:|---:|
| 614 | 149 / 79 | 787 | 12 | 352 |
| 384 | 191 / 83 | 781 | 12 | 345 |
| 256 | 221 / 83 | 772 | 17 | 337 |
| 192 | 243 / 83 | 748 | 20 | 332 |
| 128 | 274 / 83 | 688 | 25 | 324 |

Counts use the same 64-feature and ten-class limits as above with 64 query
rows required instead of one. At 128 the classifier fails both label checks.
At 192 both pass on the paired subset. Query size explains the different
weak count from the original 410-query panel. These are measurements of
ExtraTrees and GBDT, not learner performance.

[Fresh generation at 192, 256 and 384 context rows](short/README.md)
did not produce a stable replacement. At 192, balanced6 rose from 84.20%
classification coverage to 85.97% on repeat, while the real hit advantage
reversed. The separate [reconstructed classification probe](short/run.md)
retained 12 of 24 attempts with a median of 3.435 seconds.
