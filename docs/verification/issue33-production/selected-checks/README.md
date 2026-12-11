# Selected implementation verification

The integrated source at `00943c46` includes the fourth optimization round,
optional official TabICLv2 adapter and offline/user-launched Modal runner.
The `src/**/*.py` implementation fingerprint is
`d967020cdfe203b9918a61148cb9350d0be65694cb6bd2049f0cdc5275b8bfeb`,
identical to the measured candidate. This fingerprint excludes scripts and
dependencies; the Git HEAD above identifies the integrated runner and checks.
HEAD/runtime stayed fixed during these checks.
Later documentation commits do not change this runtime.

`make check` passed: **4,476 passed, 1 skipped, 6 deselected**, with one existing
sklearn classification warning. Formatting, lint, type, boundary and repository
checks passed. The [complete log](check.txt) records the exact result.

`make smoke` passed with **211 updates**, 13.307475 measured budget seconds and
543,993,856 observed peak process-tree bytes. Checkpoint recovery and RNG/source
continuation matched exactly. See the [raw smoke report](smoke.json).

| Controlled task | Initial loss | Loss after 100 steps |
| --- | ---: | ---: |
| Regression | 0.204895640 | 0.007792971 |
| Binary | 1.011964679 | 0.000049709 |
| Multiclass | 1.799789667 | 0.000078436 |

Per-task before/after raw records and the original combined-report digest are
retained alongside this file. This is smoke evidence, not learning acceptance.

`make eval-smoke` was attempted after smoke, but the CLI has no `eval` command;
the actual [error](eval-smoke.txt) is retained. No evaluation table exists.

`make test-all` passed: **9,573 passed, 1 skipped**. All **9,574 cases**
were accounted for exactly once across eight successful shards. The
[verification output](exhaustive.txt), [receipt summary](exhaustive.json) and
complete per-shard logs are retained. The summary binds the original local
receipts by SHA-256; it records counts and Beta scalar test identities, not the
full duplicated collection lists.
The earlier interrupted baseline run is not used as a pass.

Commands use the existing shared environment without synchronization/install:

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make check
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make smoke
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make eval-smoke
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make test-all \
  TEST_JOBS=8 TEST_OUT=/tmp/r0-selected-exhaustive
```

Full local logs are `/tmp/r0-selected-check.log`, `/tmp/r0-selected-smoke.log`,
`/tmp/r0-selected-eval-smoke.log` and `/tmp/r0-selected-exhaustive.log`.
The previous smoke output was preserved before running into `/tmp/r0-smoke`.
