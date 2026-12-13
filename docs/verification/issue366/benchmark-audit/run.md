# Replay the benchmark audit offline

## Verify the archived results

From the repository root with Python and NumPy, recompute the decision,
the per-suite means and the paired block intervals. This needs no raw
features, synthetic inventories or fitted models.

```bash
S=scripts/mixture366
D=docs/verification/issue366/benchmark-audit
python "$S/benchmark_report.py" | cmp "$D/summary.json" -
PYTHONPATH="$S" python -m unittest check_benchmark_audit
```

The unit checks additionally require pytest. The report checks pinned
digests for the catalog, manifest, hits and reference pools. It requires
all expected reference/ID pairs exactly once, task-specific matched counts
and hits in the range 0–100. The feature-level recount below verifies the
origin of those counts.

## Recreate the ten-table predictor pack

Use an existing [paired replay environment](../search/strata/paired.md)
with [History inventories](../search/strata/paired-results/history/README.md)
and no network. Use a new local directory for each pack and result.
Set OPENML to the cached scikit-learn openml.org directory, SK to its
sklearn/datasets package directory, PACK to the new pack directory
and OUT to a separate new output directory. Set O to the existing
paired bank root containing bank48 through bank63, the paired and
history delivery ledgers and paired-reserved-summary/sources.json.
Set W to the numeric bank root.

```bash
export PYTHONPATH="$PWD/src:$PWD/$S${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$S/benchmark_cache.py" "$OPENML" "$SK" "$PACK"
PIN=6f38f8294f3e4ae3d0b4f058de0454142959fec90fbea79dd8251f04d72b00ba
python "$S/benchmark_audit.py" "$O" "$W" "$PACK" "$OUT" --pin "$PIN"
python "$S/benchmark_report.py" "$OUT" | cmp "$D/summary.json" -
```

[The cache projector](../../../../scripts/mixture366/benchmark_cache.py)
checks [the ten source and metadata hashes](cache.csv) before parsing
the approved ARFFs. ID 3 comes from the bundled scikit-learn test file.
The other nine use the OpenML cache. All ten have one final target
column, discarded before feature conversion. This helper supports only
these pinned caches. Never point it at protocol assets.

## Audit a larger operator pack

Use a dedicated local directory containing only cleared public predictors
and a UTF-8 [manifest with this CSV header](manifest.csv). One record
per OpenML dataset ID is allowed. Omit unavailable IDs. The audit never
searches the filesystem for replacements. Input files remain local.

| Field | Contract |
| --- | --- |
| dataset | OpenML dataset ID in [scope.csv](scope.csv) |
| origin | Canonical dataset name including any relevant source alias |
| version | Source version bound to that ID |
| source_sha256 | Lowercase SHA-256 of the original source bytes |
| sha256 | Lowercase SHA-256 of the projected `<dataset>.npy` file |
| nominal | Space-separated, strictly increasing zero-based nominal column indices, or empty |
| clearance | `public-features-only` for approved inputs or `excluded` to veto an alias before opening a file |

Require explicit clearance and an independently trusted manifest SHA-256.
The operator verifies the origin, source digest, row order, target removal
and column roles when exporting. The checker verifies the pinned manifest
and actual array bytes, shapes and nominal codes. It cannot infer source
authenticity or detect every mislabeled column from an array alone.
Never supply protected IDs, aliases, evaluation files, labels, splits,
model outputs or credentials. Exclusions override a positive declaration.
A declared eligible file that is absent or invalid aborts the run.

Use one float64 NumPy matrix per supplied ID with the exact catalog shape
in original order. Remove targets, ignored fields and row IDs. Keep
original widths. Represent missing values as NaN. Encode nominal values
with nonnegative lexical integer ranks. Do not normalize, one-hot encode,
truncate, sample or pad the source. Pickle, symlinks, infinities, duplicate
IDs and repeated source or matrix digests are refused. Keep arrays and
outputs outside Git.

With PACK pointing to the supplied directory, set PIN from its approved
manifest receipt. Use the same O, W, S, Python environment and thread
limits as above. Retain the output digests separately. For a subsequent
recount, set HITS to the retained hash for this run.

```bash
python "$S/benchmark_audit.py" "$O" "$W" "$PACK" "$OUT" --pin "$PIN"
sha256sum "$OUT"/*.csv "$OUT/summary.json"
python "$S/benchmark_report.py" "$OUT" --pin "$PIN" --hits "$HITS"
```

## Empirical method

For each ID draw 614 rows without replacement using NumPy seeds
`[s, dataset]` for s from 366 through 465. Rank observed nominal levels
again inside each sample. A predictor with no finite observations in any
sample gives NO_CONTEXT for that table. It stays in the eligible denominator
and prevents a pass. No partial sequence of draws is averaged.

Use the original eight [descriptors](../../../../scripts/mixture366/measure.py)
for width, effective rank, categorical share, uniqueness, missingness,
tails, skew and correlation. For each of the 32 synthetic references,
draw equal accepted counts per task from each frozen pool using the same
seed s. The [pool pins](pools.csv) bind the ordered task, acceptance
and descriptor vectors and both matched sample sizes. The scorer checks
the paired and History ledger hashes before reconstructing deliveries.

Scale by the anchor's per-feature standard deviations with the original
floors. A hit means the distance to the nearest profile point does not
exceed the distance from the query's nearest anchor to its third distinct
neighbor by index. The [KD-tree scorer](../../../../scripts/mixture366/extra_real.py)
and [dense recount](../../../../scripts/mixture366/local_recount.py)
must agree for every table, reference and profile. Each hit count is out
of 100 draws. Average the two reference differences for each synthetic
block, then bootstrap the 16 blocks together with all their tables 20,000
times with seed 38471. Report the 2.5% and 97.5% quantiles.
