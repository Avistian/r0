# Exact categorical inverse-CDF arithmetic

This candidate replaces repeated Fraction scans with an integer inverse CDF for
exact built-in binary64/int masses and unit draws. Sampling laws, random streams,
record contents, validation coverage and admission limits are unchanged. The
existing per-validation cumulative-vector lifetime remains local to that call.

## Why the choices are identical

Each finite binary64 mass is an integer divided by a power of two. The largest
denominator is therefore divisible by every other denominator. Multiplying each
mass by that common denominator produces an exact nonnegative integer mass;
cumulative integer boundaries preserve every represented positive bin, including
subnormal masses next to large weights.

For unit draw `n/d`, total integer mass `T`, and integer boundary `B`, the original
strict comparison `n*T/d < B` is equivalent to `floor(n*T/d) < B`. Therefore
`bisect_right(boundaries, floor(n*T/d))` selects exactly the same first strictly
larger boundary. Duplicate boundaries skip zero-mass bins, and exact ties advance
to the next positive bin. No float summation or rounded normalized CDF is used.

The original unit guard remains before arithmetic, and the original no-support
error remains after the search. Legacy unusual numeric objects admitted by the
existing predicates retain the Fraction implementation: only exact built-in
float/int types enter the dyadic shortcut. This also preserves non-dyadic Rational
objects and their constructor/error behavior.

## Verification

The new public tests first passed 17 correctness cases on `660ee482` and failed
the call-count requirement: freezing a 128-draw public categorical record called
Fraction implementation functions 1,973 times instead of zero. The candidate
passes with zero such calls. This proves removal of those calls, not an elapsed
speedup for whole dataset generation.

The expanded focused suite passes 39 tests. The independent Fraction oracle checks
public choices and archived record decoding at exact boundaries, neighboring
floats, zero and negative zero, minimum subnormals, masses spanning large exponent
ranges, and widths through 256. Polynomial underflow cases test zero-mass bins.
Wrong retained choices fail validation; invalid unit guards remain unchanged.
A non-dyadic Rational spoof fixture verifies the legacy fallback. Repeated public
sampling reproduces the same retained record; freezing leaves RNG state unchanged.

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv PYTHONPATH=src \
python3 scripts/run_check.py pytest -q \
  tests/priors/test_exact_categorical_cdf.py \
  tests/priors/test_categorical_preferences.py \
  tests/priors/test_categorical_record_cost.py \
  tests/priors/test_parameter_preferences.py \
  tests/priors/test_i2_typed_batch.py
```

The seed174 typed-I2 partial profiler identified this hotspot but was interrupted
during sampling. Its instrumented elapsed time is not a generation benchmark.
Exact-workload before/after timings and full output identity checks are separate
integration work; no subsecond or GPU supply claim follows from these tests.
