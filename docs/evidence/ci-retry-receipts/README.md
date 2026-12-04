# Partial CI rerun receipt reconciliation

PR155 source `9f92065a`, run `46901748294`: quality and all six test shards
passed. The aggregate first failed downloading PyTorch. Its authorized failed-job
retry then failed because it downloaded only attempt2 artifacts, while all six
successful shards belonged to attempt1.

The workflow now downloads every attempt from the same immutable run into separate
artifact directories. Verification selects the newest attempt per shard, rejects
mixed runs, and refuses a failed/incomplete newest receipt rather than falling
back to an older success. Existing flat local receipts remain supported. Original
attempt artifacts remain retained; none are overwritten.

- RED: the existing CLI rejects two valid shard artifacts from an earlier attempt.
- GREEN: eight workflow/shard tests pass, including successful earlier shards,
  failed latest attempts, missing latest receipts and mixed-run refusal.
- Actual retained GitHub artifacts from the affected run pass the changed public
  verifier: 8132 test cases executed exactly once across six shards.

This replay qualifies receipt reconciliation, not a fresh execution of those
8132 tests. A new pushed-head GitHub run remains the final hosted gate.

## Live-base conflict resolution

Merged main `bc82c09a` into the PR with a normal merge. Both conflicting shard
files retain main's duration-balanced whole-file assignment, parallel execution,
timing records, and their tests. The receipt-selection helper is added to main's
`receipts()` boundary; the workflow retains twelve shards and its 45-minute cap.

Thirty focused workflow and Mitra inspection tests pass after resolution, and the
actual retained six-shard run still verifies all 8132 test cases. The CSV imported
unchanged from main retains its existing CRLF line endings; no base evidence was
rewritten. Full fresh-head hosted CI remains pending.

## PR180 live-base conflict resolution

Merged main `bc82c09a` normally into PR180 to remove the conflict blocking new CI.
The two shard-file conflicts retain main's duration-balanced assignment, timing
records and parallel runner, together with the latest-attempt receipt selection
and both test groups. Twelve workflow/shard tests pass after resolution. No
production generator code was conflict-edited; hosted fresh-head CI is pending.
