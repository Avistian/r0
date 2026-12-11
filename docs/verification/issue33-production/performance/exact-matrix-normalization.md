# Exact matrix normalization without high-precision decimal division

The 1,024 × 64 `graph/quad` draw at seed 173 spent substantial time in repeated
matrix normalization. A diagnostic cProfile attributed 24.593 cumulative seconds
of its 134.635 profiled seconds to `_finish`. Profiling changes wall time; these
numbers identify a hotspot and are not ordinary generation throughput.

The implementation now represents each finite binary64 input as its exact integer
numerator and power-of-two denominator. Multiplication and addition align those
power-of-two denominators exactly. Comparing absolute rational values identifies
the same normalization scale. Integer true division directly rounds the exact
ratio to binary64, instead of computing a 2,768-digit Decimal quotient first.
`math.hypot` and the final float division remain unchanged. The unnormalized path
also converts the exact rational result directly to binary64.

No random draws, matrix dimensions, distributions, validation, term limits or
replay fields change. There is no cache or retained allocation beyond the current
row. Signed zero is explicitly preserved; overflowing unnormalized output still
raises the same ValueError. Intermediate dyadic arithmetic remains exact even
when a floating product would overflow or underflow.

The fast path is used for ordinary round-to-nearest Decimal contexts with
inexact/rounded traps disabled. Nondefault rounding or those enabled traps use
the unchanged Decimal implementation. Review exposed a signed-zero difference
under `ROUND_FLOOR` and a missing `Inexact` signal; both public regressions failed
before this fallback and pass afterward. The initial paired run was stopped and
retained as rejected diagnostic evidence before fresh timing of the correction.

The public `NormalizedWeights` tests retain the previous Decimal arithmetic as an
independent oracle. They compare float hex representations over ordinary values,
random exponents, subnormals, extreme cancellation and signed zeros; public
`TransformedWeights` checks overflow rejection. Existing matrix sampling, raw draw
custody, source replay and causal weight tests also passed: 96 tests in the focused
run. Ruff and scoped Pyright passed. Full integrated repository validation remains
the parent change's responsibility.

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py pytest \
  tests/priors/test_exact_matrix_normalization.py \
  tests/priors/test_transformed_weights.py tests/priors/test_causal_weights.py \
  tests/priors/test_source_matrix_sampling.py tests/priors/test_joint_matrix_plans.py \
  tests/priors/test_raw_draw_capture.py

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/bench_family_speed.py --families graph/quad \
  --rows 1024 --features 64 --seeds 1 --seed-start 173 --limits production \
  --hash-only --timeout 120 --out /tmp/quad-exact-normalization.json
```

[The retained diagnostic](exact-matrix-normalization.json) shows exact equality of
all task array hashes, the recipe hash and source task ID between the starting
source and candidate. Its unprofiled candidate took 15.204 seconds, still above one
second. The profiled baseline must not be used as the denominator of a speedup
claim. Paired unprofiled measurements on the integrated candidate are separate.
