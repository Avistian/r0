# Third optimization round

Source `126f98498ebc8656154de879166be3fe6fad6c0c` adds exact numeric-row accounting,
row-wise native float64 freezing, integer categorical CDF boundaries, and an
early guard against oversized expected-plan snapshots. Sizes, random draws,
validation, replay and admission limits remain unchanged. Candidate correctness
tests are linked in the neighboring optimization notes; final repository checks
must be reported separately.

## Difficult typed-I2 draw

Three alternating before/after pairs repeat the retained successful regression
seed 174 at 1,024 rows × 64 requested features, one CPU numerical thread. The
baseline is `2918023de00f3e1cccb5a576c149041df30a7485`. All six workers completed;
arrays, source task identity, shapes, dtype and target metadata equal the retained
baseline. Both source trees remained unchanged throughout measurement.

| Implementation | Median seconds | Range seconds |
| --- | ---: | ---: |
| Before | 69.606 | 67.640–70.730 |
| After | 56.789 | 55.964–57.145 |

This is **1.226× faster / 18.4% less generation time** on this fixed draw, not
an all-seed result or a subsecond result. Timing covers public typed sampling,
emission and custody; setup, hash calculation and archive work are excluded.
The protocol retains the same relaxed computational budgets and actual 4 GiB
RSS / 120-second worker bounds as the earlier comparison.

The [official comparison](../../../issue33-tabicl-reference/README.md) remains
the relevant upstream reference. Its same-seed native result was 0.365951 seconds;
the new r0 median is still approximately 155× that historical single observation.
This is a diagnostic gap, **not an equivalent-law speed ratio**: the r0 partial
assembly differs in RNG, precision, function implementations, custody and the
absence of upstream's complete empirical acceptance/split-repair path. The five
admission failures and two class-coverage gaps in the broader cohort remain
unresolved observations; this successful draw does not erase them.

Raw evidence is in [matched-i2/report.json](matched-i2/report.json), with each
worker's report and result in its named subdirectory. The exact executed harness
snapshots are retained as `.py.txt` files. Reproduce from the declared existing
environment using `scripts/compare_matched_i2_speed.py`, the two source checkouts,
and the retained original schema, native and relaxed regression reports. Their
paths and hashes are retained in the worker packets; explicit schema/reference
arguments allow relocation. No package installation or cloud work is required.

## Catalog regression check

Three alternating pairs per family use 1,024 × 64, regression seed 173, one
numerical thread. All 18 trials completed with identical arrays, recipe, task
identity and archive-member hashes. Generation plus full validation is timed;
imports, hashing and archive serialization are recorded separately.

| Family | Before median seconds | After median seconds | Before/after |
| --- | ---: | ---: | ---: |
| graph/motif | 6.113 | 5.760 | 1.061× |
| graph/em | 1.331 | 1.300 | 1.024× |
| graph/lin | 1.437 | 1.401 | 1.026× |

Every motif candidate trial was faster than every baseline trial. The EM and
linear ranges overlap; do not interpret their small median differences as an
established improvement. None reaches one second. This repairs the measured
snapshot-cap overhead without asserting a universal improvement.

See [catalog-pairs/report.json](catalog-pairs/report.json) for all timings,
source identities and raw packet names. Reproduce with the retained
`compare_generation_speed.py` harness, `--families graph/motif graph/em graph/lin
--repeats 3`, the same two source checkouts, and a fresh output directory.

The [all-family timing table](census/README.md) records all 48 completed draws;
31 are below one second. Every array, recipe, source-task identity and archive
member matches the original retained 1,024-row census. These CPU results do not
establish A100 consumption, concurrent supply or a startup disk buffer.
