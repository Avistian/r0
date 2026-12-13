# GO on the full paired CPU screen

[Prepared delivery and source recovery](prepared/README.md) · [A100 handoff](prepared/capacity.md)

**Advance the revised split to implementation review.** It passed
all nine CPU checks on 32 new references in 16 inventories. The
unchanged nine-wide rule also passed this comparison. Keep both
available. Neither has a demonstrated learner advantage.

[Follow-up on 25 cached feature tables and a separate 128-column stress view](local/README.md)

[Recipe](recipe.json) · [Decisions](decisions.json) · [Matched results](summary.csv)
· [Catalog entries](catalog/README.md) · [Trial design](../paired.md) · [Earlier HOLD](../confirmation/README.md)

[Three-way comparison with the 2,400-draw History candidate](history/README.md)

## Which result answers which question?

| Evidence | Revised split | Nine-wide |
| --- | --- | --- |
| Earlier 32 references, blocks 32–47 | Designed after that trial | HOLD, classification missed once |
| First six new references, blocks 48–50 | HOLD, local classification | HOLD, local classification |
| All 32 new references, blocks 48–63 | GO | GO |
| Production and learner evidence | Pending | Pending |

The first six are included in the 32. Both policies passed the
synthetic thresholds on all 32. The local classification mean on
the first six lagged native by 0.2283 and 0.2117 table equivalents.
The broader comparison reversed that mean. All earlier results
remain part of the evidence. Across both 32-reference comparisons
the original nine-wide rule passed synthetic coverage on 63 of 64.
The revision has only the second comparison. Comparing 32/32 with
63/64 would not establish that the revision is superior.

## Results on the same 32 references

| Measure | Revised split | Nine-wide | Candidate 6 | Native |
| --- | ---: | ---: | ---: | ---: |
| Synthetic coverage passes | 32 | 32 | 28 | 29 |
| Classification minimum | 85.42% | 85.69% | 82.84% | 84.33% |
| Classification minimum q10 | 85.67% | 85.92% | 83.19% | 83.71% |
| Regression minimum | 81.19% | 81.52% | 83.56% | 83.83% |
| Regression minimum q10 | 81.40% | 81.51% | 83.41% | 82.85% |
| Local classification / 17 | 10.864 | 10.861 | 11.336 | 10.577 |
| Local regression / 3 | 1.102 | 1.073 | 0.934 | 0.890 |
| OpenML classification / 394 | 230.40 | 230.47 | 276.37 | 222.00 |
| OpenML regression / 103 | 75.00 | 75.00 | 78.13 | 75.00 |
| CC18 classification / 72 | 44.11 | 44.12 | 46.84 | 41.00 |
| TabArena classification / 38 | 31.27 | 31.27 | 29.01 | 29.00 |
| TabArena regression / 13 | 11.00 | 11.00 | 11.00 | 11.00 |
| BeyondArena classification / 98 | 34.58 | 34.59 | 37.75 | 30.00 |
| BeyondArena regression / 44 | 20.00 | 20.00 | 20.24 | 20.00 |

Candidate 6 uses twice the 1,200-draw budget. The local panel uses
actual table descriptors. Catalog rows use width with missingness
or class count. Their denominators overlap. Do not sum them or
interpret metadata gains as predictive accuracy. The native comparison
uses its own acceptance filter. q10 is the tenth percentile across
20 matched subsamples. [Direct recounts](primary-direct.csv) check
the distance calculation and both reported statistics per reference.

## How strong is the result?

The revision retained 1,004 of 1,008 original deliveries in 15 blocks
and 1,003 in one [block](changes.csv). The local classification gain
over nine-wide was 0.0028 table equivalents and the regression gain
was 0.0291. Both descriptive intervals include zero. The original
rule had more synthetic headroom on these same references.

[Paired differences](differences.csv) first average the two references
per inventory, then resample the 16 inventories 20,000 times with seed
38471. The empirical 2.5% and 97.5% quantiles for local classification
versus native span −0.095 to +0.682 tables. Regression spans +0.024 to
+0.391. California housing gained 6.91 hits per 100 subsamples and
house prices gained 14.31. These intervals describe variation across
generated inventories conditional on fixed real tables. They exclude
uncertainty about new benchmark datasets and repeated policy search.

## Delivery, cost and gaps

Across 19,200 proposals, 19,126 were accepted and 16,128 delivered.
Every inventory delivered 654 classification and 354 regression tasks.
Of 824 classification proposals at least 819 passed ExtraTrees and
at most nine were weak. Upstream medians ranged from 0.139 to 0.212
seconds. See [per-inventory counts](inventories.csv) and [family counts](primary-families.csv).

The 504 unchanged and 96 augmented graph responses make up 59.52%
of deliveries. The other 408 use six alternative response mechanisms.
All feature arrays originate from the upstream generator. This is a
seven-response candidate. It does not cover the full generator
portfolio. Nine delivered tables per inventory exceeded 64 active
columns, three to eight had fewer than five and three had feature-
dependent missing values. Median [interaction gains](primary-probes.csv)
were 4.34 and 1.40 percentage points. Only 19 of 5,664 regression
deliveries were hard under the GBDT threshold. The [matched audit](regression.md)
locates most of that loss at target replacement.

The full CPU screen uses a different, pinned upstream core. Reconstructed
I2 remains above its timing target. The public training profile, loader
and sustained A100 capacity still need validation. No paid run or
protected evaluation was part of this comparison.

## Reproduce

Follow the [paired replay](../paired.md) and then run

```bash
python "$S/paired_results.py" "$O" "$O/paired-reserved-summary"
```

The recipe manifest identifies the split and script hashes. The
underlying scalar policy lock alone identifies both variants and
cannot distinguish them. Its supplemental allocation is part of the
identity. The report checks that the original six-reference decision
is unchanged, both full decisions use all 32 seeds and the audit
reconciles 476,160 distinct source hashes across all 64 inventories.

[Effective breadth](breadth/README.md) · [CPU preparation](scaling/README.md)

The local reviewer archive `r0-366-v5-paired-GO-0379f57d.zip` contains
1,097 evidence files, a hash manifest and a reading guide. It excludes
raw input arrays. Archive SHA-256 is
`0379f57d5034775d395905d92f084c73d7a088030c541ce36fc2ce8d11fec5f3`.

See the [open-data challenger replay](open-challengers/README.md) for all 20 profiles on these same references.
