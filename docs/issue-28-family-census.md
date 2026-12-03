# Finite causal/network family census

This packet addresses issue #28's across-seed structural and functional review,
including a before/after diagnostic view. It is an authored exploration grid,
not a reproduction of any paper's joint prior or evidence of training benefit.
The [nineteen-decision map](issue-28-acceptance-map.md) retains the broader scope.

## Observed results

On source head `adbca61198a8ed92fb2ece473aa87e81dd1d67f9`, all 204 sampled
candidates completed generation, save, archive load and exact tensor/recipe replay:
17 families × 12 fixed IDs, with four regression, four binary and four multiclass
tasks per family. Each task has 64 rows, 32 context rows and three features.
All 17 zero-mechanism and 17 saturated controls remain valid saved tasks; all
17 stricter caller-budget controls refuse as expected. No final case failed.

Seven network presets vary widths, depth, dropout, activation and parameter law.
Ten graph families cover forward/layered/redirection, Cauchy, attachment,
chain/fork/collider motifs, rewrites and disconnected geometry. The frozen
[selected IDs](research/issue-28-family-census/selected.csv) precede execution;
constructor choices are explicit in `scripts/issue28_family_census/candidates.py`.
Observed structural counts include fixed motif families with one structure;
that is not presented as structural diversity. Per-task rows retain numerical
score dispersion, graph depth/edge/component counts and diagnostic flags.

The report-only view retains tasks with maximum score-channel population standard
deviation above `1e-8` and no saturation/disconnected diagnostic flag. It excludes
37 of the 204 sampled candidates and all 34 deliberately weak controls. All
archives remain saved, including exclusions. This view does not use target labels,
does not change generation, and is neither a source rejection policy nor a
training-selection or learnability proof. Internal constant-state flags alone do
not necessarily make a task's output constant. The [family table](research/issue-28-family-census/families.csv)
retains both denominators, type counts and structural histograms.

A separate fixed-input comparison evaluates the 84 saved network mechanisms on
the same 49-point grid. Its 126 within-family/type pairs have zero exactly equal
raw responses; 123 correlations are defined and three are undefined because of
a constant response. These are raw score coordinates, without class permutation
alignment, and do not establish source-distribution equivalence. Archive decoding
validates retained RNG replay; no new mechanisms, labels or fitting are sampled.
[Pair values](research/issue-28-family-census/response-pairs.csv) and
[denominators](research/issue-28-family-census/response-receipt.json) are retained.

## Reproduction and custody

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 scripts/run_check.py python scripts/inspect_issue28_families.py \
  --output /tmp/issue28-census-fresh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 scripts/run_check.py python scripts/inspect_issue28_response_diversity.py \
  --census /tmp/issue28-census-fresh --output /tmp/issue28-responses-fresh
```

The raw packet includes every archive, selected row traces, first-seed network
response slices, full records and original driver hashes. Compact CSVs retain
all 255 outcomes, archive bindings and phase costs. The
[receipt](research/issue-28-family-census/receipt.json) binds the full local export
ZIP and raw JSONs. The executed census driver was subsequently changed only by
type annotations and `typing.cast`; original executed hashes are preserved in
[environment](research/issue-28-family-census/environment.json), with published
hashes separately recorded. No rerun after those typing-only edits is claimed.

The historical first run remains in the raw export. It exposed a real legacy
causal decoder caller-limit defect, fixed with independent RED/GREEN and legacy
byte comparison in [PR276](https://github.com/Avistian/r0/pull/276). It also had
harness errors (a missing Cauchy offset and incorrect control runtime access).
Those failed attempts are not included in the final 255-case pass denominator.

Phase costs use monotonic clocks, including elapsed failed phases. Construction
may include calibration/fitting; those costs are not falsely separated. The
whole process peaked at 422,068,224 RSS bytes on a shared CPU host; timings are
not throughput benchmarks. This packet did not execute online acknowledgements,
GPU/hosted generation or model training. Online delivery has separate public
verification linked in the acceptance map; GPU/hosted acceptance remains pending.
