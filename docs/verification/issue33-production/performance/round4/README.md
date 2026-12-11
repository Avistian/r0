# Fourth round: faster primary case, mixed catalog results

The user requested an aggressive experiment, then revised acceptance to keeping
a candidate if it performs better than the previous implementation. Subsecond
generation remains the goal, but is no longer the acceptance requirement.

The selected candidate changes operation-prefix validation to a trie, eliminates
runtime typing casts in metadata paths, and compares admitted finite float rows
without scalar Python recursion. Every value/type, admission and independent
replay check remains. Public corruption/compatibility tests and independent
static reviews passed. These timings measure the combination, not each change
individually.

## Full typed-I2 comparison

Three alternating before/after pairs repeat the original successful regression
seed 174 at **1,024 rows × 64 requested features**, one numerical thread. All six
workers completed and matched the retained arrays, task identity, shape, dtype
and target metadata. Source trees stayed unchanged throughout.

| Implementation | Median seconds | Range seconds |
| --- | ---: | ---: |
| Previous (`8a84b549`) | 53.637 | 51.617–54.581 |
| Candidate (`6fc38d0d`) | 50.810 | 50.562–52.142 |

Every paired candidate trial was faster. The median fell **5.3%** (1.056×), but
the ranges overlap. These are descriptive fixed-draw results, not a significance
test. The candidate remains far above one second and far behind the historical
native upstream observation; this does not establish equivalent-law speed.
The broader comparison's five admission failures and two class-coverage gaps
remain retained limitations, not fixed by this optimization.

Raw [matched results](matched-i2/report.json) include all six worker packets.
The identity reference was assembled from the completed sampled worker in the
[fresh profile](../bold-profile/README.md), with protocol settings from the
original retained cohort. [Reference](comparison-reference.json) records that
provenance explicitly; its sampled duration is not used as a baseline timing.
The driver reran fresh timed before/after workers for every pair.

## Catalog pairs

Three alternating pairs per family use regression seed 173 at 1,024 × 64.
All 30 trials retained identical arrays, recipes, task identities and archive
member hashes. Timings include generation and full validation, excluding setup,
hashing and archive writing, which remain separate in the raw records.

| Family | Previous median (s) | Candidate median (s) | Interpretation |
| --- | ---: | ---: | --- |
| graph/lin | 1.286 | 1.356 | Slower median; overlapping ranges |
| graph/motif | 5.621 | 5.500 | Slightly faster median; overlapping ranges |
| graph/source-i2 | 2.870 | 2.617 | Every candidate trial faster than every baseline trial |
| graph/prod | 9.816 | 9.847 | No clear improvement; overlapping ranges |
| graph/quad | 12.999 | 12.788 | Every candidate trial faster than every baseline trial |

This is **not a universal speedup**. The linear median worsened by 5.5%; product
showed no meaningful change. Selection rests on the primary comparison and
the production-I2/quadratic improvements, with these tradeoffs kept visible.
No production mixture or A100 supply improvement is inferred from this table.
See [catalog raw results](catalog-pairs/report.json).

The [new all-family table](census/README.md) records 48/48 completed draws, with
31 observed generation times below one second. Every array, recipe, task
identity and archive member matches the previous census. This does not qualify
maximum shapes, tail seeds or target-hardware throughput.

An independent [audit](audit.json), with its [reproduction script](audit.py.txt),
recomputed every summary and checked all retained identities and source hashes.
It found no discrepancies, including the reported linear regression.

## Source and reproduction

The measured candidate was `6fc38d0d`; integrated runtime at `555fe9ea` has the
same `src/**/*.py` implementation fingerprint:
`d967020cdfe203b9918a61148cb9350d0be65694cb6bd2049f0cdc5275b8bfeb`.
Use the integrated commit for a remotely available equivalent runtime. The
raw packets preserve the historical measured checkout identities.

Exact executed drivers and worker helpers are retained as `.py.txt`. Using the
existing environment and fresh output directories:

```bash
python scripts/compare_matched_i2_speed.py --before /path/to/8a84b549 \
  --after /path/to/555fe9ea --baseline-report /path/to/comparison-reference.json \
  --repeats 3 --out /tmp/round4-matched-fresh
python scripts/compare_generation_speed.py --before /path/to/8a84b549 \
  --after /path/to/555fe9ea \
  --families graph/lin graph/motif graph/source-i2 graph/prod graph/quad \
  --repeats 3 --out /tmp/round4-catalog-fresh
```

Relocate the pinned upstream/schema-reference paths consistently using the
driver's explicit schema/reference arguments. The baseline reference binds the
same original request, relaxed admission budgets and actual 4 GiB / 120-second
supervision. No package installation, paid compute or model download was used.
