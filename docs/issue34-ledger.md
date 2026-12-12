# Reconcile results

Run `python3 scripts/run_check.py r0 summary results/runs/fixture-34.json`
to re-score the committed fixture and verify both indexes. Start with the
leaderboard record path and SHA-256. Match its attempt ID, record digest and
protocol digest to the ledger. Compare the usage columns with the record's
embedded usage receipt. The synthetic meter reports six CPU seconds over three
wall seconds. Storage charges are unknown, so the two known cents cannot be
reported as a settled bill. Fixtures carry no spend authority.

For each **new** record, the single writer in the guarded lane runs

```bash
python3 scripts/run_check.py r0 leaderboard record "results/runs/$run.json"
python3 scripts/run_check.py r0 ledger append --run "$run" --trigger workflow_dispatch --device from-run-record
python3 scripts/run_check.py r0 summary "results/runs/$run.json"
```

The trigger is workflow context. The device and amounts always come from
the record. Use UTC timestamps, nonnegative decimal strings in USD and
UNKNOWN for missing charges. Measured resource counters are separate from
estimates, reservations and settled charges. Keep the provider receipt or
meter reference in usage.source and retain its original evidence for review.
Do not add estimates to settled charges. Record every retry as a fresh attempt
under the same run ID with its own filename. Failed and interrupted records
need a status, error, protocol, IDs and usage, and produce only a ledger entry.
Never replace the earlier record. After interruption inspect both files,
append only a missing row and reconcile before opening the results PR.
A corrupt source or index needs review. This offline command checks arithmetic
and provenance against committed sources. Provider authenticity and the
release checkpoint bytes require separate inspection.
