# Exact GP covariance workspace

At the unchanged 1,024 × 64, seed-173 production-candidate draw, three alternating
fresh-process pairs measured median generation/validation time **21.3161 → 20.3105
seconds** (1.0495×, approximately 4.7% faster). This remains far above one second.
It is one fixed draw on this CPU, not a claim for every GP recipe or hardware.
No shape, kernel count, random law, validation or exact factorization was removed.

The profile attributed 17.76 of 18.51 generation seconds to covariance construction;
the exact eigensolve and root were not its main bottleneck. This draw contains 29
kernel components, including five Gibbs and five spectral kernels, across hundreds
of coordinate contributions. The profile was diagnostic under concurrent work;
the paired timings were run in a separate quiet window with one numerical thread.

The change computes the same covariance entries in row blocks, preserving each
entry's arithmetic and the full exact eigensolve. It keeps both orientations of
spectral entries: blindly mirroring them could change floating-point results.
If a block encounters an invalid value, dense traversal reproduces the original
first-error ordering. No approximation or reduction in validation is introduced.

All six paired array hashes, recipe hashes and task identities agree. The candidate
archive's card, predictor and truth member hashes also match the retained original
[1,024 × 64 census](../generation-1024/08-analytic-gp.json). A mixed stationary,
Gibbs, spectral and rational-quadratic fixture at 288 support points retained exact
scores and mechanism JSON in both sum and product modes.

A separate public-generation memory fixture (1,024 × 3, 32 calibration rows, one
Matern-5/2 component, seed 173) reduced peak traced allocation from **108,233,714 to
44,781,975 bytes** (~59% lower). This includes the full exact solve and task but
excludes imports; it is not process RSS or a bound for all GP configurations.
The regression first failed at 108,233,589 bytes against its 80 MiB bound, then
passed. Existing exact, multiscale and nonstationary GP checks passed as well.

## Reproduction

Run from the repository root in the project environment, with no competing CPU
work when interpreting elapsed times:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python docs/verification/issue33-production/performance/benchmark_gp_workspace.py \
  --baseline-source docs/verification/issue33-production/performance/gp-kernels-before.py.txt \
  --out /tmp/gp-workspace-new.json
```

The retained baseline file is exactly `kernels.py` from
`986087e545fe4e89ffefd09cf44d972c504354d3`. The harness loads only its two numerical
implementation functions into a namespace with the current public recipe classes,
then calls the existing public family-generation benchmark in each fresh process.
The baseline functions and candidate are the only intended implementation change.
The retained paired results were collected by the equivalent original driver
`gp-paired-driver.py.txt`; the command above adds configurable paths and records
source hashes. Import time is outside the reported generation/validation interval.

[Summary and source hashes](gp-workspace-summary.json), `gp-workspace-pair-0.json`
through `gp-workspace-pair-5.json`, and
[archive member receipt](gp-workspace-archive.json) retain the measurements.
Reproduce the memory and mathematical checks through public generation:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  pytest tests/priors/test_gp_workspace.py tests/priors/test_exact_gp.py \
  tests/priors/test_multiscale_gp.py tests/priors/test_nonstationary_gp.py
```
