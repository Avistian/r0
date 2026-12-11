# Optional official source verification

This verifies the optional source slice described in the
[user guide](../../official-tabicl-source.md). It does not qualify an A100 or
integrate the native source into production prepared-manifest/rolling planning.

## Actual official source

The retained [exact harness](native-smoke.py.txt) ran against the clean official
commit `5cbfd7911897f727e858bafab0ebc4eca513a97c` using existing local dependencies,
one persistent CPU worker, one numerical thread, socket audit blocking and
offline flags. No package installation, network/model/data download or cloud
execution occurred. [Source manifest](source-manifest.json) binds the adapter
files and harness used; dependency versions and imported paths are in each
native receipt.

| Actual native task | Fixed rows × features | Context/query | Replay | Saved-group roundtrip | Shared trainer |
| --- | --- | --- | --- | --- | --- |
| [Regression](regression.json) | 32 × 4 | 16 / 16 | Exact task 0 after task 1 | Exact episode, unavailable scores preserved | 2 updates, 4 fresh task IDs |
| [Classification](classification.json) | 32 × 4 | 16 / 16 | Exact task 0 after task 1 | Exact episode, unavailable scores preserved | 2 updates, 4 fresh task IDs |

Graph overlap and empirical dataset filters/retries remain enabled. Native
classification allows up to three classes and validates actual vocabulary in
both splits. Canonical arrays preserve upstream float32 values as float64;
scores are `(32, 0)` and probabilities unavailable. Trainer PASS means bounded
optimizer updates completed, not learning-quality acceptance.

Timing counters in these receipts were captured while other checks could run.
They are diagnostic overhead accounting, **not** replacement numbers for the
[quiet comparison](../issue33-tabicl-reference/README.md).

To repeat with the same already-installed optional dependencies, copy the exact
harness to a `.py` path and run the command in the source manifest with a fresh
output directory. Paths are explicit; adapt them to a compatible existing
environment and retain the new environment identity separately.

## Isolated process-boundary tests

The 21 public tests in `tests/generation/test_official_tabicl.py` use an explicitly
labeled external worker fixture, not an imitation scientific generator. They
cover persistent reuse, task replay, native variable classes, archive conversion,
pending acknowledgement and checkpoint resume through the shared trainer,
parent RNG preservation, timeout/crash/nonfinite cleanup, seed/split validation,
memory admission, bounded repeated failures, header validation before array
allocation, cursor boundaries, exact non-first failure identity, conversion
failure retention, and descendant cleanup after worker-leader exit.

Seven RED findings were reproduced before the lifecycle/receipt fixes; the
non-first failure receipt had a separate RED case. All 21 tests subsequently
passed. Focused Ruff and strict Pyright checks passed. Full combined repository
checks are performed by the integrating branch after this slice is committed.

Static independent reviewers accepted the lifecycle, bounded transport,
provenance and failure identity changes. The optional source retains one latest
failure receipt; callers must archive it to retain a multi-attempt failure log.
