# Operation ownership scan: exact tuple length hoist

This candidate computes an exact built-in operation tuple's length once per
ownership lookup instead of once per event. It retains the full event scan,
original slice/equality comparisons, ordering, and returned event tuple. No
index, cache, serialized field, admission budget, or validation check is added or
removed. Other operation types retain the original repeated length behavior.

A prefix early stop was considered and rejected. Although a newly validated
`JointSamplingRecord` has contiguous operation prefixes, public plan validation
does not reconstruct the record first. A corrupted record can reopen a prefix
after unrelated events; skipping the tail could conceal extra owned decisions.
The new public corruption test requires those extra decisions to remain visible
and rejected.

## Verification

At baseline `126f9849`, public width-plan validation over 513 events made 516
`len` calls and failed the new cost assertion. The candidate makes four calls
and returns the same valid plan. Other public tests verify missing prefixes,
descendant ownership, late reopened-prefix corruption, and the original repeated
`len` observations for a tuple subclass. Tests import only the priors facade.

The focused set passes 71 tests; Ruff, scoped Pyright and independent static
review also pass:

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv PYTHONPATH=src \
python3 scripts/run_check.py pytest -q \
  tests/priors/test_operation_event_cost.py \
  tests/priors/test_joint_path_validation_cost.py \
  tests/priors/test_joint_sampling.py \
  tests/priors/test_source_matrix_sampling.py \
  tests/priors/test_i2_typed_batch.py
```

The earlier partial typed-I2 profiler identified this lookup as a hotspot, but
its instrumented durations are not performance evidence for this candidate.
No elapsed speedup, subsecond dataset generation, or GPU supply claim is made
from call counts. Integrated validation and coordinated workload timing remain
separate work.
