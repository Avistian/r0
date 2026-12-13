# Reproduce the locked comparison

Use the repository Python environment and the same [offline dependencies](../search/strata/paired-results/public/README.md#reproduce).
Run from the root of the checkout. Use ordinary Python with assertions
enabled. No benchmark or protected data is involved.

## Recount the retained observations

The local archive listed in the [results](README.md) contains synthetic
descriptors, probe scores, source fingerprints, decisions and raw-generation
receipts. It omits the input arrays, upstream checkout and ranking library.
Set `ARCHIVE` to the verified ZIP path. Use the SHA-256 printed in the
results before extracting.

```bash
set -eu
S=scripts/mixture366
D=docs/verification/issue366/confirmation
export PYTHONPATH="$PWD/src:$PWD/$S${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=$(mktemp -d)
python -m zipfile -e "$ARCHIVE" "$R"
(cd "$R" && sha256sum --quiet -c SHA256SUMS)
python "$S/fresh_recount.py" "$R"
python "$S/fresh_summarize.py" "$R"
for name in blocks.csv measurements.csv cells.csv summary.json hashes.csv; do
  cmp "$R/$name" "$D/$name"
done
```

The [recount](../../../../scripts/mixture366/fresh_recount.py) verifies
file hashes and matched sample counts. It checks every coverage score
with dense distances against the existing KD-tree implementation.
The [summary](../../../../scripts/mixture366/fresh_summarize.py) separately
checks the 16-block range, schedule identities, family-role counts,
selector-specific quotas and aggregate arithmetic. The two selectors
share proposals. Do not add their denominators.

## Recreate the observations from the pinned source

Use the same exports above. Set `UPSTREAM` to the existing extracted
source with its archive alongside it, and `LIB` to the verified
`r0-366-split-library-b65bf74b.bin`. This is a long CPU replay on Linux.
Allow at least 14 GiB of free space. Use an empty directory.

```bash
R=$(mktemp -d)
cp "$D/plan.md" "$R/"
python "$S/fresh_generate.py" "$R/raw" "$UPSTREAM" 6
python "$S/fresh_evaluate.py" "$R" "$LIB"
python "$S/fresh_recount.py" "$R"
python "$S/fresh_summarize.py" "$R"
for name in blocks.csv measurements.csv cells.csv summary.json; do
  cmp "$R/$name" "$D/$name"
done
```

The original jobs generated and evaluated consecutive blocks concurrently,
with checks paused during repository verification. The public scripts run
in sequence and stop if an expected input is missing. They name the official
Revised split explicitly so they also work before the constructor default
changes in [#393](https://github.com/Avistian/r0/pull/393). Recipe identities
are identical. Use the same numerical libraries for byte comparisons.
Receipts include elapsed time, so newly generated hashes will differ.
These wall times should not be used to size a production system.

The original drivers and their logs remain in the archive. The recorded
base revision predates the constructor change. The original run used
[the preparation branch](https://github.com/Avistian/r0/commit/a7ad08afd1774a711be6d355a45f5127404a93bf).
Block 70 was independently replayed on the earlier base with the explicit
profile. All five probe files matched byte for byte, and both selectors
returned the same decisions as before. Altering each of four retained
files separately stopped the recount.
