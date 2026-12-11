# Independent review

Review base: `39ba3d052d3df1a3ee9e6ea75b50aec8a8feec2e`.
Two reviewers used separate fresh contexts and read-only access. The final
review distinguishes finite evidence acceptance from the repository checks,
which are recorded separately.

## Standards

No remaining blocking findings. Earlier concerns about stage names, task-varying
samples and source identity were addressed with explicit labels, task IDs and
retained runtime/harness identities. A discovered empty-profile deadline defect
was reproduced, fixed and independently rechecked. The legacy receipt converter
now rejects unsupported repeat counts/statuses instead of guessing.

The reviewer independently matched the retained summary, current runtime hash,
archived measured harness hash, source patch, raw report hashes and schedule
hashes. The README preserves noisy regressions and excludes GPU-capacity and
production-readiness claims. Duplicated continuous finiteness semantics remain a
nonblocking performance tradeoff; exact output comparisons and validation tests
cover the changed path.

## Spec

No remaining blocking findings. The reviewer independently checked 48 assemblies
× three task kinds, 11 reference routes and eight supply strata; all 163 cases,
configured shapes, 135 successful ordinary case measurements, 28 matching
refusals and 431 matching completed task/episode sample pairs. The final
instrumented graph/MLP timeout remains separate from ordinary measurements.

Final delivery receipts match their raw files. Runtime identity and alternating
process order for these probes are operator-recorded provenance, not properties
independently attested by each worker receipt. The final raw path and distinction
between the measured archived harness and subsequent collector-only deadline
fix are documented following review.

Totals: Standards 0 open blocking findings; Spec 0 open blocking findings.
Neither axis certifies target-GPU performance.

## Reproduction

Run `audit_census.py` to recompute the summary and tables from retained receipts.
The deadline reproducer generates no dataset:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python \
  docs/verification/issue33-families/check_census_deadline.py
```

It failed with an empty-profile `TypeError` before the fix and now preserves all
three successful fixture task IDs and the separate profiling timeout.

The public work-budget checks also failed against the original runtime:
81,179 dataclass inspections exceeded the 10,000 budget, and continuous episode
conversion made 1,024 scalar decodes instead of zero. Both pass against the
optimized runtime. These are operation counts, not latency or GPU claims.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/r0-family-baseline-source/src \
  /home/avist/Projects/r0/.venv/bin/python -m pytest \
  tests/generation/test_online_metadata_overhead.py \
  tests/priors/test_episode_preparation_cost.py
# Expected: two failures against baseline 39ba3d05.

UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py pytest \
  tests/generation/test_online_metadata_overhead.py \
  tests/priors/test_episode_preparation_cost.py
# Expected: two passes against the optimized source.
```

Local logs: `/tmp/r0-family-public-red.log` (two failures),
`/tmp/r0-family-final-focused.log` (two passes),
`/tmp/r0-family-deadline-red.log` and `/tmp/r0-family-deadline-green.log`.
