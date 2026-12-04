# Finite fitted-backend compatibility evidence

Issue #29's compatibility input now has an executable 90-cell local matrix:
5 backends (DT, ExtraTrees, RF, GBDT, XGBoost) × 3 backend tasks (regression,
binary, multiclass) × 2 fit schemas (continuous, mixed numeric/coded categories)
× 3 outer population resampling modes (full, shared bootstrap, independent
bootstrap). Each cell fits two siblings from one authored 48-row population.
This is a finite fixture, not every backend configuration or a source-profile
reproduction. Coded categories use numeric thresholds, not native categorical splits.

## Reproduce and inspect without the test runner

From the repository root, with the locked environment installed:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/verify_tree_compatibility/run.py \
  --out /tmp/tree-compatibility-new
```

The destination must not exist. Optional `--backend`, `--task`, `--schema`, and
`--resampling` select smaller slices. The command exits unsuccessfully if any
cell fails; exceptions remain in per-cell `failure.json`, with the complete
proposed/passed/failed denominator in `summary.json`. There are no retries.

Each cell retains the fitted graph, fit rows and indices, backend parameters,
backend oracle predictions, emitted predictions, exact threshold and adjacent
float32/float64 probes, a saved task archive, phase timings and sibling outputs.
`hashes.json` covers every packet file. Reviewers can independently refit the
native model from retained rows/parameters and compare those raw arrays.
The XGBoost JSON export is also compared with the independently refitted model.
For sklearn, `native_model_matches` is null (not applicable): no serialized native
model comparison is claimed. Prediction parity remains mandatory.
Sklearn classification compares probabilities as well as predicted labels;
XGBoost compares its emitted native output directly. Its separate sklearn
probability-error field is zero by convention, not a second probability check.
Tolerance is 1e-12 for sklearn and 2e-6 for XGBoost.

Permutation and chunking must preserve outputs exactly. Archive replay must
preserve inputs, targets and recipe bytes while backend fitting entrypoints
raise on use. A separate NumPy SeedSequence reconstruction checks bootstrap
indices. `joint-probes.json` retains five common rows and both sibling outputs,
correlation (null for constant outputs), equal-output fraction and exact frozen
function duplication. Output semantics distinguish regression values, sklearn
class labels and XGBoost probabilities. Numeric correlation/equality are not
classification agreement: a separate class-label disagreement uses native sklearn
labels or XGBoost threshold 0.5/argmax, and is null for regression. Those five rows do not estimate distribution-wide
correlation or downstream usefulness. The archive is a functional regression
wrapper: the task axis describes fitted backend semantics, not an end-to-end
classification training benchmark.

## Retained observation and limits

[Summary](examples/tree-compatibility/summary.json) and
[per-cell measurements](examples/tree-compatibility/matrix.csv) retain the local
observation: **90 proposed, 90 passed, 0 failed, 0 queued, 0 consumed**. Consumed
means supplied to training, not generated for verification. The summary records
core source identity, verifier content hashes, versions and host platform.
The CSV is a compact projection; the command reconstructs full raw packets.
Timing columns measure this tiny CPU fixture with one thread, not production
throughput. Population construction, oracle refitting and archive I/O are separate
in full packets; fit/export is a combined phase. Costs and GPU throughput are
NOT_MEASURED. Source-profile equivalence is NOT_VERIFIED; downstream benefit is
NOT_MEASURED. No paid runs or data downloads were performed.

Known scope boundaries: no missing/non-finite fit inputs, native categorical
splits, arbitrary multioutput classification, every hyperparameter/backend
version, GPU fits, or production-scale populations are covered. Model-leaf,
soft/oblique and authored extreme-tree cards have separate evidence. Source laws
still marked UNKNOWN in the source-option inventory remain UNKNOWN. This matrix
supplies tree-side evidence to F1.boundary.06 and M2.outer.06; mixture frequencies,
family routing and complete cross-family reports belong to issue #30.
