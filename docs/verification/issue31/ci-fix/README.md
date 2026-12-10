# PR 353: float32 computation, float64 comparison defaults

The original hosted run [48511380630](https://github.com/Avistian/r0/actions/runs/48511380630)
failed only test shard 10 (and consequently the aggregate check). The regression
query-isolation assertion observed an absolute difference of 2.9802322387695312e-6,
relative difference 2.4411876159020954e-7. `assert_close` selected float64 defaults
of rtol=atol=1e-7 because original-unit decoding returns float64, despite the model
performing its arithmetic in float32. The previously accepted forward/replay
contract is rtol=1e-5, atol=1e-6.

The exact test passes on this local ARM CPU. A bounded 100-seed local probe also
failed to reproduce the x86 CI discrepancy; the hosted failure is the RED evidence,
not a claimed local reproduction. `local-numerics.json` shows float32 raw outputs,
float64 decoded outputs, identical fitted preprocessing and no query keys on the
three original regimes. No model parameters, code, saved examples or notebook pin
were changed.

The fix gives regression comparisons across forward passes explicit contract
tolerances. Direct decoding arithmetic and exact weight reload checks retain their
previous tolerances. The failing test now names each regime separately and checks
fitted state and retained numeric inputs exactly, plus the actual attention key
count. These structural checks do not depend on prediction tolerances.

```sh
UV_CACHE_DIR=/tmp/r0-issue31-uv \
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 scripts/run_check.py pytest tests/model -q
```

Result: 17 passed. Temporarily replacing ICL `rows[:c]` keys with all `rows`, or
fitting numeric statistics on all rows, each causes the three parameterized
isolation cases to fail. The mutation logs are retained; both source files were
restored byte-for-byte before the green run. The same mutation reproduction
instructions as the parent verification README apply, using
`tests/model/test_contracts.py::test_all_missing_constant_and_extreme_context_do_not_use_queries`.
The original failure log remains unchanged. Hosted confirmation must be read from
the latest PR check run; local success alone does not establish the x86 result.
