# Preserve float bits while freezing rows in C

Exact, two-dimensional native-float64 NumPy arrays now convert each row with
`tolist()` before making its immutable tuple. This avoids one Python conversion
callback per scalar. Other dtypes, dimensions and ndarray subclasses retain the
original scalar path. Matrix values, dimensions and validation remain unchanged.
Only one temporary row list is retained, not a second full matrix.

The public point-realization test compares centers, factors and innovations
bit-for-bit with the independently captured raw draws. Its original implementation
at `660ee482` made 12,320 freezing-generator callbacks and failed the new bound of
1,186. The optimized implementation passes that bound and all bit comparisons.
This is work-count evidence, not a generation latency claim.

Independent review also checked 19 differential cases against the exact original
function: signed zero, subnormals, infinities, quiet/signaling NaN payload bits,
unusual strides and layouts, readonly and empty arrays, other dtypes, subclasses,
object conversion and invalid dimensions. Python float types, bits, exceptions
and warnings matched with NumPy 2.5.5. The [result](matrix-freeze-review.json) and
[historical isolated-function probe](matrix-freeze-review.py.txt) are retained.
The probe extracts the original and candidate functions for comparison; it is
not a supported module interface. Peak RSS and workload speed remain unmeasured.

The public check and 34 adjacent point/raw-draw tests pass:

```bash
UV_PROJECT_ENVIRONMENT=/path/to/existing/.venv OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/run_check.py pytest \
  tests/priors/test_frozen_matrix_cost.py tests/priors/test_joint_point_plans.py \
  tests/priors/test_raw_draw_streams.py tests/priors/test_raw_draw_capture.py
```
