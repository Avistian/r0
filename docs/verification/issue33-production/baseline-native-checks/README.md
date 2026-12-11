# Baseline verification before the fourth optimization round

Runtime source `8a84b549` passed `make check`: **4,446 passed, 1 skipped,
6 deselected**. Static checks passed. The first attempt caught only unformatted
Python examples in the new native-source guide; formatting was repaired before
the successful run. This is baseline evidence, not final selected-source coverage.

`make smoke` passed with **211 updates**, 14.160209 measured budget seconds and
544,194,560 observed peak process-tree bytes. Checkpoint recovery and RNG/source
continuation matched exactly. See [raw smoke report](smoke.json).

| Controlled task | Initial loss | Loss after 100 steps |
| --- | ---: | ---: |
| Regression | 0.204895640 | 0.007792971 |
| Binary | 1.011964679 | 0.000049709 |
| Multiclass | 1.799789667 | 0.000078436 |

Per-task before/after raw records and the original combined-report digest are
retained alongside this file. This is smoke evidence, not learning acceptance.

`make eval-smoke` could not run because this checkout has no `eval` CLI command;
the actual [error](eval-smoke.txt) is retained. No evaluation result is claimed.

The baseline exhaustive run at `/tmp/r0-final-native-exhaustive` was deliberately
interrupted when the user revised candidate acceptance to better performance
than baseline. It is **not a pass**. Its interruption receipt and partial logs
remain local. Final exhaustive validation must run on the selected implementation
after the candidate comparison and Modal-runner integration.

Commands used the existing shared environment without synchronization/install:

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make check
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make smoke
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make eval-smoke
```

Full logs: `/tmp/r0-final-native-check-2.log`,
`/tmp/r0-final-native-smoke.log`, `/tmp/r0-final-native-eval-smoke.log`.
The previous smoke output was preserved before running into `/tmp/r0-smoke`.
