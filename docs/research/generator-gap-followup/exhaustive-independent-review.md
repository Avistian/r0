# Independent exhaustive receipt reconciliation

Source head: `03c2c74a84506778842373dc7fbc873216fb5d4e`.
Raw directory: `/tmp/r0-gap-final-exhaustive-03c2c74`.
Summary: `/tmp/r0-gap-followup-status/docs/research/generator-gap-followup/exhaustive-receipt.json`.
Summary SHA256: `8ab508e6a1852ec037e89bfa1a939cea6f17b77d0fac87d26e29e90491f05094`.

PASS for counts, integrity and coverage: all eight raw receipt byte counts and
SHA256 hashes match the indexed summary. All eight raw log hashes match, and
published shard logs are byte-identical. Each shard has exit status zero and
identical selected/finished multisets. All shards share the same 8,793-unique-node
collection; the global finished multiset equals that collection exactly once.
JUnit independently totals 8,793 tests, one skipped, zero failures and zero errors:
**8,792 passed and one skipped**.

Timing remains inconsistent: aggregate reported wall time is **1,171.33 seconds**,
while maximum per-shard pytest elapsed time is **1,225.21 seconds**. Both values are
retained; they do not establish a coherent exhaustive wall-time benchmark. The
separate fast-run 243.06-second measurement is not inferred from these receipts.

Reviewer: issue28 agent. Read-only artifact reconciliation; no test execution,
source generation or repository mutation. This checks retained results, not an
independent rerun of the exhaustive suite.
